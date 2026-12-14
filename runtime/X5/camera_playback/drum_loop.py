"""X6 score, in quarter notes. No UI, audio or device dependencies.

As in FL2's snapGrid, T grids divide real time. Ordinary grids split each
swung half of a beat equally. Never quantize an existing hit again on zoom,
snap selection or a change of tempo.
"""
from dataclasses import dataclass
import math

from .tempo import DEFAULT_BPM, parse_bpm, swing_events

BASS, SNARE = 49, 51  # FL3 C#4 and D#4
BARS = 8
BEATS = 4 * BARS
PPQ = 24  # exactly divisible by 8 (32nds) and 12 (32nd triplets)
SNAPS = {f'1/{n}': 4 * PPQ // n for n in (1, 2, 4, 8, 16, 32)}
SNAPS.update({f'1/{n} T': 8 * PPQ // (3 * n) for n in (2, 4, 8, 16, 32)})
MAX_BPM = 120
# Conservative floor until mission preflight provides the real J6 reference.
SNARE_GAP = .438
# Never ask the bass for a faster cadence than the previous 120 BPM quarters.
# The 50 ms K pulse alone is NOT a measurement of mechanical recovery.
BASS_GAP = 60 / MAX_BPM
RIDE_GAP = 20 / MAX_BPM  # shortest interval at the old maximum triplet tempo


def parse_swing(text):
    """Accept percentages or ratios. Keep the common triplet preset exact."""
    try:
        if ':' in text:
            a, b = map(float, text.split(':'))
            if not (math.isfinite(a) and math.isfinite(b) and a > 0 and b > 0):
                raise ValueError
            value = a / (a + b)
        else:
            percent = float(text.strip().removesuffix('%'))
            value = 2/3 if percent in (66.67, 66.667) else percent / 100
        if .5 <= value <= .75:
            return value
    except ValueError:
        pass
    raise ValueError('Enter 50–75% or a ratio such as 2:1')


def beat_at(tick, swing, triplet=False):
    if triplet:
        return tick / PPQ
    beat, part = divmod(tick, PPQ)
    half = PPQ // 2
    return beat + (swing * part / half if part < half else
                   swing + (1 - swing) * (part - half) / half)


@dataclass(frozen=True)
class Hit:
    pitch: int
    tick: int
    triplet: bool = False

    def __post_init__(self):
        if self.pitch not in (SNARE, BASS):
            raise ValueError('Only D#4 snare and C#4 bass are available')
        if (type(self.tick) is not int or not 0 <= self.tick < PPQ * BEATS or
                self.tick % (2 if self.triplet else 3)):
            raise ValueError('Hit is outside the eight-bar snap grid')

    def beat(self, swing):
        return beat_at(self.tick, swing, self.triplet)


def gaps(beats, period):
    """Pairs of indices, including the last → first gap, in seconds."""
    for i, beat in enumerate(beats):
        j = (i + 1) % len(beats)
        yield i, j, (beats[j] + (BEATS if not j else 0) - beat) * period


@dataclass(frozen=True)
class DrumLoop:
    bpm: float = DEFAULT_BPM
    swing: float = 2/3
    hits: frozenset[Hit] = frozenset()

    def __post_init__(self):
        try:
            bpm = parse_bpm(self.bpm)
            if bpm > MAX_BPM:
                raise ValueError
        except ValueError:
            raise ValueError('Enter a BPM from 20 to 120') from None
        object.__setattr__(self, 'bpm', bpm)
        swing_events(self.bpm, self.swing)  # validate the common clock
        object.__setattr__(self, 'hits', frozenset(self.hits))
        if not all(isinstance(h, Hit) for h in self.hits):
            raise ValueError('Invalid drum hits')

    @property
    def period(self):
        return 60 / self.bpm

    def beats(self, pitch):
        return tuple(sorted(h.beat(self.swing) for h in self.hits if h.pitch == pitch))

    def conflicts(self, snare_gap=SNARE_GAP):
        """Find all offending markers. Never delete, move, or skip a hit."""
        bad, messages = set(), []
        if self.period * (1 - self.swing) < RIDE_GAP - 1e-9:
            messages.append('Ride offbeats too close — reduce swing or BPM')
        for pitch, name, minimum in ((SNARE, 'Snare', max(SNARE_GAP, snare_gap)),
                                     (BASS, 'Bass', BASS_GAP)):
            lane = sorted((h for h in self.hits if h.pitch == pitch),
                          key=lambda h: h.beat(self.swing))
            beats = [h.beat(self.swing) for h in lane]
            reported = False
            for i, j, gap in gaps(beats, self.period):
                if gap < minimum - 1e-9:
                    if not reported:
                        wrap = ' (8 → 1)' if j == 0 else ''
                        messages.append(f'{name}{wrap}: {gap*1000:.0f} ms apart, need ≥ {math.ceil(minimum*1000)} ms')
                        reported = True
                    bad.update((lane[i], lane[j]))
        return bad, '   ·   '.join(messages)

    def checked(self, snare_gap=SNARE_GAP):
        _, issue = self.conflicts(snare_gap)
        if issue:
            raise ValueError(issue)
        return self


class SnareLoopGrid:
    """Immutable onsets, absolute deadlines. The worker owns only a cursor."""
    def __init__(self, epoch, period, beats, minimum):
        self.epoch, self.period, self.beats = epoch, period, tuple(beats)
        if (not self.beats or not math.isfinite(epoch) or
                not math.isfinite(period) or period <= 0 or
                not all(0 <= b < BEATS for b in self.beats) or
                any(gap < max(minimum, SNARE_GAP) - 1e-9
                    for _, _, gap in gaps(self.beats, period))):
            raise ValueError('Invalid snare loop or insufficient recovery time')
        self.index = self.cycle = 0

    @property
    def at(self):
        return self.epoch + (self.cycle * BEATS + self.beats[self.index]) * self.period

    @property
    def measure(self):
        return int(self.beats[self.index] // 4)

    @property
    def beat(self):
        return 1 + self.beats[self.index] % 4

    def advance(self):
        self.index += 1
        if self.index == len(self.beats):
            self.index = 0
            self.cycle += 1
