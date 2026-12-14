"""One TONOR stream, bounded handoff, valid ADC clocks; no fallback microphone."""
from dataclasses import dataclass
import queue
import time

import numpy as np

from cymbal_detector.audio_clock import block_start_monotonic
from cymbal_detector.audio_input import microphone_input

SAMPLE_RATE = 16000
BLOCK_SIZE = 320  # 20 ms, as in X5's waveform preview.


@dataclass(frozen=True)
class AudioBlock:
    started_at: float
    adc_time: float
    samples: np.ndarray


class MicrophoneBlocks:
    def __init__(self):
        self.blocks = queue.Queue(maxsize=25)  # At most 500 ms, never unbounded lag.
        self.error = None

    def callback(self, data, frames, timing, status):
        # No model work, drawing, printing or blocking operations on PortAudio.
        if self.error is not None:
            return
        try:
            if status:
                raise RuntimeError('Microphone capture gap: ' + str(status))
            if data.ndim != 2 or data.shape != (frames, 1) or frames <= 0:
                raise ValueError('Invalid microphone block shape')
            started = block_start_monotonic(time.monotonic(), timing.currentTime,
                                            timing.inputBufferAdcTime)
            samples = np.array(data[:, 0], dtype=np.float32, copy=True)
            if not np.isfinite(samples).all():
                raise ValueError('Non-finite microphone samples')
            self.blocks.put_nowait(AudioBlock(started, float(timing.inputBufferAdcTime), samples))
        except queue.Full:
            self.error = 'Inference fell behind: audio queue full. Stopped rather than skipping samples.'
        except Exception as exc:
            self.error = str(exc)


def microphone_blocks(stop, announce):
    # The existing helper chooses TONOR by stable PipeWire source, sets routing
    # for this process only, and refuses a different/default microphone.
    with microphone_input('TONOR TD510 Dynamic Mic') as (device, source):
        # Import AFTER routing, in a fresh spawned process on every restart.
        import sounddevice as sd
        capture = MicrophoneBlocks()
        with sd.InputStream(device=device, samplerate=SAMPLE_RATE, channels=1,
                            dtype='float32', blocksize=BLOCK_SIZE,
                            callback=capture.callback) as stream:
            announce('waiting', 'TONOR opened; waiting for valid audio · ' + str(source))
            last_block = time.monotonic()
            while not stop.is_set():
                if capture.error:
                    raise RuntimeError(capture.error)
                if not stream.active:
                    raise RuntimeError('TONOR stream stopped. Check the microphone and press Start.')
                try:
                    block = capture.blocks.get(timeout=.05)
                except queue.Empty:
                    if time.monotonic() - last_block > 2:
                        raise RuntimeError('No TONOR audio for two seconds. Check connection and press Start.')
                    continue
                if capture.error:
                    raise RuntimeError(capture.error)
                last_block = time.monotonic()
                yield block


def file_blocks(path, stop, announce):
    """Paced saved-audio verification mode. Never imports PortAudio or opens a mic."""
    import soundfile as sf
    with sf.SoundFile(path) as audio:
        if audio.samplerate != SAMPLE_RATE:
            raise ValueError('Offline preview WAV must be 16 kHz; live TONOR conversion is handled by PipeWire.')
        announce('waiting', 'OFFLINE FILE · ' + str(path))
        origin, samples_seen = time.monotonic(), 0
        while not stop.is_set():
            samples = audio.read(BLOCK_SIZE, dtype='float32', always_2d=True)
            if not len(samples):
                return
            samples = samples.mean(axis=1)
            started = origin + samples_seen / SAMPLE_RATE
            samples_seen += len(samples)
            if stop.wait(max(0., origin + samples_seen / SAMPLE_RATE - time.monotonic())):
                return
            yield AudioBlock(started, started, samples)
