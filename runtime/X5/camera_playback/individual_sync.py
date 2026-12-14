"""Individual acoustic calibration against a host-monotonic beat grid. No I/O.

One probe estimates command-to-onset latency; at least one separate verification
must pass. Never use notification arrival time, paired hits, or an overall
convergence timeout. Mechanical/readiness failures remain the owner's concern.
"""
from dataclasses import dataclass, field
from heapq import merge
from itertools import count
import math

from .drum_loop import BASS, BEATS

ORDER = ('ride', 'hihat', 'snare', 'bass')
CALIBRATION_BPM = 90.
PERIOD = 60. / CALIBRATION_BPM
TOLERANCE = .030
# Retain the existing hi-hat association bound; also comfortably covers the
# unchanged arm downstrokes. Outside-window sounds are not latency evidence.
ONSET_WINDOW = .450
SUBMIT_LEAD = .250
SEND_TOLERANCE = .020
AUDIO_BACKLOG_LIMIT = 3.


@dataclass
class Attempt:
    number: int
    instrument: str
    target: float
    due: float
    delay_used: float | None
    commanded: float | None = None
    prediction: float | None = None
    hits: list = field(default_factory=list)


class IndividualCalibration:
    def __init__(self, epoch, playback_period, *, bass_enabled=True, snare_enabled=True,
                 log=lambda row: None):
        if not all(math.isfinite(x) for x in (epoch, playback_period)) or playback_period <= 0:
            raise ValueError('Invalid individual calibration clock')
        self.epoch, self.playback_period, self.log = epoch, playback_period, log
        self.order = tuple(name for name in ORDER if
                           (name != 'bass' or bass_enabled) and
                           (name != 'snare' or snare_enabled))
        self.offsets = {name: None for name in self.order}
        self.watermarks = {name: None for name in self.order}
        self.index = self.count = 0
        self.attempt = None
        self.earliest = epoch
        self.active = True
        self.ride_prediction = None
        self.last_result = None

    @property
    def complete(self):
        return self.index == len(self.order)

    @property
    def instrument(self):
        return None if self.complete else self.order[self.index]

    def plan(self, now):
        """Owner calls only after both arms and any prior reopen have finished.

        Skip grid slots while awaiting finalized audio/return; never rush a
        second attempt or stretch the stroke to maintain nominal 90 BPM.
        """
        if not self.active or self.complete or self.attempt is not None:
            return None
        name = self.instrument
        delay = self.offsets[name]
        lead = delay or 0.
        earliest_target = max(now + SUBMIT_LEAD, self.earliest) + lead
        tick = max(0, math.ceil((earliest_target - self.epoch) / PERIOD))
        target = self.epoch + tick * PERIOD
        self.count += 1
        self.attempt = Attempt(self.count, name, target, target-lead, delay)
        self.log(dict(kind='attempt', instrument=name, attempt=self.count,
                      target=target, due=target-lead, delay=delay,
                      phase='measure' if delay is None else 'verify'))
        return self.attempt

    def sent(self, instrument, number, at, *, prediction=None):
        a = self.attempt
        if not self.active or a is None or (instrument, number) != (a.instrument, a.number):
            return  # Late status from a cancelled/previous attempt has no authority.
        if a.commanded is not None:
            return
        if not math.isfinite(at) or not -.001 <= at-a.due <= SEND_TOLERANCE:
            raise RuntimeError('Individual calibration command missed its release deadline')
        if instrument == 'ride':
            if prediction is None or not math.isfinite(prediction) or not 0 < prediction <= .8:
                raise RuntimeError('Ride release lacks its existing motion-lead prediction')
            a.prediction = prediction
        a.commanded = at
        self.log(dict(kind='command', instrument=instrument, attempt=number,
                      commanded=at, due=a.due, prediction=prediction))

    def feed(self, instrument, messages):
        if not self.active or instrument not in self.watermarks:
            return
        for message in messages:
            if message.get('instrument', 'ride') != instrument:
                continue
            if message.get('kind') == 'progress':
                value = message.get('finalized_at')
                if (isinstance(value, (float, int)) and not isinstance(value, bool)
                        and math.isfinite(value)):
                    self.watermarks[instrument] = max(value, self.watermarks[instrument] or -math.inf)
            a = self.attempt
            if message.get('kind') != 'hit' or a is None or a.instrument != instrument:
                continue
            value = message.get('event_at')
            if (isinstance(value, (float, int)) and not isinstance(value, bool)
                    and math.isfinite(value) and a.due-.001 <= value <= a.due+ONSET_WINDOW+SEND_TOLERANCE):
                # Bound memory even with a noisy detector; >1 remains ambiguous.
                if len(a.hits) < 8:
                    a.hits.append(float(value))

    def evaluate(self, now, *, recovered):
        a = self.attempt
        if not self.active or a is None:
            return None
        if a.commanded is None:
            if now > a.due + .250:
                raise RuntimeError('Calibration command acknowledgement missing; no blind retry')
            return None
        end = a.commanded + ONSET_WINDOW
        watermark = self.watermarks[a.instrument]
        if watermark is None or watermark < end:
            if now > end + AUDIO_BACKLOG_LIMIT:
                raise RuntimeError('Calibration audio backlog exceeded 3 seconds; not a missed hit')
            return None
        if not recovered:
            return None
        hits = [t for t in a.hits if a.commanded <= t <= end]
        row = dict(kind='result', instrument=a.instrument, attempt=a.number,
                   target=a.target, commanded=a.commanded, delay_used=a.delay_used,
                   hits=len(hits), passed=False)
        if len(hits) == 1:
            onset = hits[0]
            measured = onset-a.commanded
            error = onset-a.target
            passed = a.delay_used is not None and abs(error) <= TOLERANCE + 1e-9
            # Absolute latency, not an accumulated correction from old events.
            if not passed:
                self.offsets[a.instrument] = measured
            if a.instrument == 'ride':
                self.ride_prediction = a.prediction
            if passed:
                self.index += 1
            row.update(onset=onset, measured_delay=measured, error=error, passed=passed,
                       result='verified' if passed else 'estimated' if a.delay_used is None else 'adjusted')
        else:
            row['result'] = 'missing' if not hits else 'ambiguous'
        row['offset'] = self.offsets[a.instrument]
        self.log(row)
        self.last_result = row
        # Hi-hat retains a FULL playback quarter closed and a FULL quarter open.
        # Slower calibration spaces attempts; it does not alter motor speed.
        spacing = max(PERIOD, 2*self.playback_period if a.instrument == 'hihat' else PERIOD)
        self.earliest = a.commanded + spacing
        self.attempt = None
        return row

    def stop(self):
        self.active = False
        self.attempt = None


def accessory_bar(epoch, period, offsets, bar, *, bass_enabled=True):
    """Fixed individual leads on the shared SOUND grid, never ride feedback."""
    rows = []
    for index in range(4*bar, 4*bar+4):
        target = epoch+index*period
        rows.append(dict(instrument='hihat', command='B' if index % 2 else 'O',
                         at=target-offsets['hihat'], sound_target=target, index=index))
        if bass_enabled:
            rows.append(dict(instrument='bass', command='K', at=target-offsets['bass'],
                             sound_target=target, index=index))
    return sorted(rows, key=lambda e: (e['at'], e['instrument']))


def loop_batches(epoch, loop, offsets):
    """Send the existing ESP writer bounded, time-ordered groups of commands.

    A late-bar kick may need to be sent *after* the next bar's hat (or vice
    versa) because their measured leads differ. Merge by command time, not
    by score bar. Never split a close pair across an idle/GUI handoff.
    """
    beats = loop.checked().beats(BASS)
    period = loop.period

    def hats():
        for i in count():
            target = epoch + i * period
            yield dict(instrument='hihat', command='B' if i % 2 else 'O',
                       at=target-offsets['hihat'], sound_target=target, index=i)

    def kicks():
        if beats:
            for cycle in count():
                for beat in beats:
                    i = cycle * BEATS + beat
                    target = epoch + i * period
                    yield dict(instrument='bass', command='K', at=target-offsets['bass'],
                               sound_target=target, index=i)

    batch = []
    for event in merge(hats(), kicks(), key=lambda row: row['at']):
        # Both lanes are >=500 ms apart internally, so one of any two
        # consecutive gaps is >=250 ms. At most nine events per handoff.
        if len(batch) >= 8 and event['at'] - batch[-1]['at'] >= .200:
            yield batch
            batch = []
        batch.append(event)
