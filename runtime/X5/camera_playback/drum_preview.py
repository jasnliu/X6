"""Audio-only MuldjordKit playback. No microphone or motor imports."""
from itertools import count
from pathlib import Path
import subprocess
import threading
import time
import wave

import numpy as np

from .drum_loop import BASS, BEATS, SNARE

RATE = 48000
KIT = Path(__file__).with_name('muldjordkit')


def load_kit():
    samples = {}
    for pitch in (BASS, SNARE):
        with wave.open(str(KIT / f'{pitch}.wav'), 'rb') as source:
            if (source.getframerate(), source.getnchannels(), source.getsampwidth()) != (RATE, 2, 2):
                raise ValueError('Invalid MuldjordKit sample format')
            samples[pitch] = np.frombuffer(source.readframes(source.getnframes()), '<i2').reshape(-1, 2)
    return samples


def blocks(loop, samples, frames=1024):
    """Bounded mixing, with tails across bar 8 and no tail before first Play."""
    hits = sorted((hit.beat(loop.swing), hit.pitch) for hit in loop.hits)
    if not hits:
        raise ValueError('Add a snare or bass hit to preview')
    starts = ((round((cycle * BEATS + beat) * loop.period * RATE), samples[key])
              for cycle in count() for beat, key in hits)
    upcoming = next(starts)
    active = []
    for first in count(0, frames):
        end = first + frames
        while upcoming[0] < end:
            active.append(upcoming)
            upcoming = next(starts)
        mix = np.zeros((frames, 2), dtype=np.int32)
        for at, sample in active:
            start, stop = max(at, first), min(at + len(sample), end)
            mix[start-first:stop-first] += sample[start-at:stop-at]
        active = [(at, sample) for at, sample in active if at + len(sample) > end]
        yield mix.clip(-32768, 32767).astype('<i2').tobytes()


class Preview:
    """PulseAudio/PipeWire backpressure paces a writer, never the Tk control loop."""
    def __init__(self, loop):
        self.epoch = self.error = None
        self.stopped = threading.Event()
        self.process = subprocess.Popen(
            ['paplay', '--raw', '--format=s16le', '--channels=2', f'--rate={RATE}',
             '--latency-msec=50', '--stream-name=X6 MuldjordKit'],
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        threading.Thread(target=self._play, args=(loop,), daemon=True, name='kit-preview').start()

    def _play(self, loop):
        try:
            with self.process.stdin as stream:
                for block in blocks(loop, load_kit()):
                    if self.stopped.is_set():
                        break
                    stream.write(block)
                    if self.epoch is None:
                        self.epoch = time.monotonic()
        except Exception as exc:
            if not self.stopped.is_set():
                self.error = f'Preview audio unavailable: {exc}'
        finally:
            self.stop()
            self.process.wait()

    def stop(self):
        self.stopped.set()
        if self.process.poll() is None:
            self.process.terminate()
