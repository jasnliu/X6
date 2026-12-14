"""Serial inference owner and timestamp alignment; independent of Tk and X5."""
from collections import deque
import math
import queue
import time

from .candidates import CANDIDATES, load_detector
from .capture import SAMPLE_RATE, microphone_blocks, file_blocks


class SampleClock:
    """Map a sample-indexed onset back to its actual capture block, not receipt time."""
    def __init__(self):
        self.blocks = deque(maxlen=200)  # Four seconds, longer than any candidate delay.
        self.samples_seen = 0
        self.expected_adc = None

    def add(self, block):
        if not (math.isfinite(block.started_at) and math.isfinite(block.adc_time)):
            raise ValueError('Invalid audio clock')
        if self.expected_adc is not None and abs(block.adc_time - self.expected_adc) > .010:
            raise RuntimeError('ADC timestamp discontinuity: stopped rather than compressing a capture gap.')
        count = len(block.samples)
        if not count:
            raise ValueError('Empty audio block')
        self.blocks.append((self.samples_seen, self.samples_seen + count, block.started_at))
        self.samples_seen += count
        self.expected_adc = block.adc_time + count / SAMPLE_RATE

    def onset(self, seconds):
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError('Invalid detector onset')
        index = round(seconds * SAMPLE_RATE)
        for first, last, start in reversed(self.blocks):
            if first <= index < last:
                return start + (index - first) / SAMPLE_RATE
        raise RuntimeError('Detector onset is outside retained captured audio')


def consume(detector, blocks, send, stop):
    clock = SampleClock()
    for block in blocks:
        if stop.is_set():
            return
        end = block.started_at + len(block.samples) / SAMPLE_RATE
        if time.monotonic() - end > .5:
            raise RuntimeError('Audio processing backlog exceeded 500 ms. Press Start to retry.')
        clock.add(block)
        send(dict(kind='audio', started_at=block.started_at, samples=block.samples))
        events = detector.push(block.samples)
        detected_at = time.monotonic()
        for event in events:
            onset = clock.onset(float(event['time']))
            if onset > detected_at + .05:
                raise RuntimeError('Detector returned an onset later than captured audio')
            send(dict(kind='hit', instrument=event['instrument'], event_at=onset,
                      detected_at=detected_at, score=float(event['score'])))
    # Do not inject synthetic silence into a live stream on Stop, switch or EOF.
    # Pending last ~1 s may be intentionally unreported; no false boundary hits.


def run_worker(candidate, output, stop, wav=None):
    """Spawn target. This process owns its model and, in live mode, the one mic."""
    def send(message):
        try:
            output.put_nowait(message)
        except queue.Full as exc:
            raise RuntimeError('Display fell behind; stopped instead of dropping waveform/markers.') from exc

    def announce(state, detail):
        send(dict(kind='status', state=state, detail=detail))

    blocks = None
    try:
        announce('loading', 'Loading ' + CANDIDATES[candidate][0] + '…')
        import torch
        torch.set_num_threads(2)
        torch.set_num_interop_threads(1)
        # Deliberately do NOT call the offline experiment's initialize(): its
        # hardware prohibition remains intact for offline experiments/tests.
        detector = load_detector(candidate)
        if stop.is_set():
            return
        blocks = file_blocks(wav, stop, announce) if wav else microphone_blocks(stop, announce)
        consume(detector, blocks, send, stop)
        announce('stopped', 'Stopped' if stop.is_set() else 'Saved audio ended · last pending detections were not flushed')
    except Exception as exc:
        # Error status must survive a full UI queue; remove only queued display
        # packets, never continue the detector after dropping captured audio.
        message = dict(kind='status', state='error', detail=str(exc))
        for _ in range(257):
            try:
                output.put_nowait(message)
                break
            except queue.Full:
                try:
                    output.get(timeout=.01)
                except queue.Empty:
                    pass
    finally:
        if blocks is not None:
            blocks.close()
        # Retain final statuses on normal EOF/errors. During Stop the old UI
        # generation is intentionally ignored and must not block on pipe flush.
        if stop.is_set():
            output.cancel_join_thread()
        else:
            output.close()
            output.join_thread()


class WorkerController:
    """Nonblocking GUI-side lifecycle; one child at a time, latest selection wins."""
    def __init__(self, *, wav=None, context=None):
        import multiprocessing as mp
        self.context = context or mp.get_context('spawn')
        self.wav = str(wav) if wav else None
        self.process = self.output = self.stop_event = None
        self.pending = None
        self.stop_at = None
        self.active_candidate = None

    @property
    def busy(self):
        return self.process is not None or self.pending is not None

    def request(self, candidate):
        if candidate not in CANDIDATES:
            raise ValueError('Unknown candidate')
        self.pending = candidate
        self._signal_stop()

    def _signal_stop(self):
        if self.process is not None and self.stop_at is None:
            self.stop_event.set()
            self.stop_at = time.monotonic()

    def stop(self):
        self.pending = None
        self._signal_stop()

    def poll(self):
        messages = []
        if self.process is not None:
            # During a switch/Stop, ignore old-generation markers completely.
            if self.stop_at is None:
                for _ in range(256):
                    try:
                        messages.append(self.output.get_nowait())
                    except queue.Empty:
                        break
            elif time.monotonic() - self.stop_at > 4 and self.process.is_alive():
                self.process.kill()  # Escalation is limited to this disposable child.
            elif time.monotonic() - self.stop_at > 3 and self.process.is_alive():
                self.process.terminate()
            if not self.process.is_alive():
                # The child can finish between the first drain and this check.
                if self.stop_at is None:
                    for _ in range(256):
                        try:
                            messages.append(self.output.get_nowait())
                        except queue.Empty:
                            break
                if self.process.exitcode and self.stop_at is None:
                    messages.append(dict(kind='status', state='error',
                                         detail=f'Preview worker exited ({self.process.exitcode}). Press Start to retry.'))
                self.process.join(timeout=0)
                self.process.close()
                self.output.close()
                self.output.cancel_join_thread()
                self.process = self.output = self.stop_event = None
                self.active_candidate = None
                self.stop_at = None
        if self.process is None and self.pending is not None:
            candidate, self.pending = self.pending, None
            self.output = self.context.Queue(maxsize=256)
            self.stop_event = self.context.Event()
            self.process = self.context.Process(target=run_worker,
                args=(candidate, self.output, self.stop_event, self.wav), daemon=True)
            try:
                self.process.start()
            except Exception as exc:
                self.process.close()
                self.output.close()
                self.output.cancel_join_thread()
                self.process = self.output = self.stop_event = None
                messages.append(dict(kind='status', state='error', detail='Could not start preview worker: '+str(exc)))
                return messages
            self.active_candidate = candidate
            messages.append(dict(kind='status', state='loading', detail='Loading ' + CANDIDATES[candidate][0] + '…'))
        return messages

    def close(self):
        """Fallback cleanup for an exception/mainloop exit, never touching other processes."""
        self.stop()
        if self.process is not None:
            self.process.join(timeout=3)
            if self.process.is_alive():
                self.process.terminate()
                self.process.join(timeout=1)
            if self.process.is_alive():
                self.process.kill()
                self.process.join(timeout=1)
            self.poll()
