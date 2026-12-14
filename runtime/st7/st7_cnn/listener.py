"""One capture, exact frozen CNN inference, ADC onsets and finalized watermarks.

No motor/ROS interface. X5 supervises this child and routes its four tagged
outputs. --wav is saved-file verification only, explicitly not an ADC clock.
"""
import argparse
import json
import math
import os
import queue
import signal
import threading
import time

from .deployment import (LABELS, MODEL_ID, MODEL_NAME, SAMPLE_RATE,
                         MAX_AUDIO_DELAY_SECONDS, load_detector, verify)


def metadata(instrument):
    return dict(instrument=instrument, label=LABELS[instrument],
                model_id=MODEL_ID, model_name=MODEL_NAME)


class StreamAdapter:
    """No retiming/rethresholding: only map sample positions to capture clocks."""
    def __init__(self, detector, *, clock_kind='portaudio_adc_monotonic'):
        from st7_preview.engine import SampleClock
        self.detector = detector
        self.clock = SampleClock()
        self.clock_kind = clock_kind
        self.last_finalized = -1
        self.last_watermark = -math.inf

    def listening(self, source):
        return [dict(status='listening', **metadata(name), sample_rate=SAMPLE_RATE,
                     timestamp_clock=self.clock_kind, capture_source=source,
                     normality={'enabled': False, 'reason': 'Not defined for the frozen Local CNN candidate'},
                     maximum_audio_delay_seconds=MAX_AUDIO_DELAY_SECONDS)
                for name in LABELS]

    def process(self, block, *, now=None):
        entered_at = time.monotonic() if now is None else now
        end = block.started_at + len(block.samples) / SAMPLE_RATE
        if entered_at-end > .5:
            raise RuntimeError('Audio processing backlog exceeded 500 ms; no skipped samples')
        if end > entered_at+.05:
            raise RuntimeError('Audio capture clock is in the future')
        self.clock.add(block)
        events = self.detector.push(block.samples)
        detected_at = time.monotonic() if now is None else now
        messages = []
        for event in events:
            instrument = event['instrument']
            if instrument not in LABELS or event['label'] != LABELS[instrument]:
                raise RuntimeError('CNN returned an unexpected target')
            onset = self.clock.onset(float(event['time']))
            if onset <= self.last_watermark or onset > end or onset > detected_at+.05:
                raise RuntimeError('CNN onset violates the published capture watermark')
            messages.append(dict(event='HIT', **metadata(instrument),
                time_since_start=float(event['time']), event_monotonic=onset,
                score=float(event['score']), normality_score=None, normality_enabled=False,
                notification_monotonic=detected_at))
        # The pure-CNN guard returns/rejects every candidate synchronously.
        # Its neural finalization frame is the actual completed interval, not
        # wall time minus an assumed delay. Emit progress AFTER all its hits.
        neural = self.detector.neural
        finalized_sample = int(neural.finalized)*80 - int(neural.prefix)
        if finalized_sample >= 0 and finalized_sample > self.last_finalized:
            watermark = self.clock.onset(finalized_sample / SAMPLE_RATE)
            if watermark < self.last_watermark or watermark > end:
                raise RuntimeError('Invalid finalized audio interval')
            for instrument in LABELS:
                messages.append(dict(event='AUDIO_PROGRESS', **metadata(instrument),
                    finalized_monotonic=watermark, captured_monotonic=end,
                    notification_monotonic=detected_at))
            self.last_finalized, self.last_watermark = finalized_sample, watermark
        return messages


def microphone_blocks(device, stop, opened):
    from cymbal_detector.audio_input import microphone_input
    from st7_preview.capture import MicrophoneBlocks, BLOCK_SIZE
    with microphone_input(device) as (selected, source):
        # The X5 bridge sets the named TONOR route before PortAudio import.
        import sounddevice as sd
        capture = MicrophoneBlocks()
        with sd.InputStream(device=selected, samplerate=SAMPLE_RATE, channels=1,
                            dtype='float32', blocksize=BLOCK_SIZE,
                            callback=capture.callback) as stream:
            opened(source or os.environ.get('PULSE_SOURCE'))
            last = time.monotonic()
            while not stop.is_set():
                if capture.error:
                    raise RuntimeError(capture.error)
                if not stream.active:
                    raise RuntimeError('TONOR capture stopped')
                try:
                    block = capture.blocks.get(timeout=.05)
                except queue.Empty:
                    if time.monotonic()-last > 2:
                        raise RuntimeError('No TONOR audio for two seconds')
                    continue
                if capture.error:
                    raise RuntimeError(capture.error)
                last = time.monotonic()
                yield block


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='TONOR TD510 Dynamic Mic')
    parser.add_argument('--verify-only', action='store_true', help='Hash checks only; no model/capture')
    parser.add_argument('--wav', help='Paced 16 kHz saved-file replay; no microphone, distinct clock tag')
    args = parser.parse_args()
    if args.verify_only:
        print(json.dumps(verify() | dict(hardware_used=False)), flush=True)
        return 0
    stop = threading.Event()
    def stopped(*_): stop.set()
    previous = {s: signal.signal(s, stopped) for s in (signal.SIGINT, signal.SIGTERM)}
    def emit(message): print(json.dumps(message, allow_nan=False), flush=True)
    blocks = None
    try:
        import torch
        torch.set_num_threads(2)
        torch.set_num_interop_threads(1)
        detector = load_detector()
        adapter = StreamAdapter(detector, clock_kind=(
            'saved_file_monotonic' if args.wav else 'portaudio_adc_monotonic'))
        def opened(source):
            for message in adapter.listening(source): emit(message)
        if stop.is_set():
            return 0
        if args.wav:
            from st7_preview.capture import file_blocks
            # file_blocks announces after validating/opening the saved audio.
            blocks = file_blocks(args.wav, stop, lambda *_: opened('OFFLINE FILE: '+args.wav))
        else:
            blocks = microphone_blocks(args.device, stop, opened)
        for block in blocks:
            if stop.is_set(): break
            for message in adapter.process(block): emit(message)
        # Never pad/flush a stopped live stream or pretend synthetic silence was captured.
        for name in LABELS: emit(dict(status='stopped', **metadata(name)))
        return 0
    except Exception as exc:
        for name in LABELS: emit(dict(status='error', **metadata(name), detail=str(exc)))
        return 1
    finally:
        if blocks is not None: blocks.close()
        for sig, handler in previous.items(): signal.signal(sig, handler)


if __name__ == '__main__':
    raise SystemExit(main())
