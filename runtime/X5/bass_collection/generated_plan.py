"""Finite bass-v1 collection protocol; no device access at import/check time."""
from collections import Counter
import math
import random

COUNTS = {'bass_only': 40, 'bass_ride': 80, 'bass_hihat': 20,
          'bass_snare': 20, 'bass_ride_hihat': 20, 'bass_ride_snare': 20,
          'bass_ride_hihat_snare': 20, 'negative': 80}
NEGATIVES = ('ride', 'ride_hihat', 'ride_snare', 'ride_hihat_snare',
             'ride', 'hihat', 'snare', 'background')
SPLITS = ('train', 'val', 'test')


def make_plan():
    rows = []
    for kind, count in COUNTS.items():
        for index in range(count):
            split = 'train' if index < count * .6 else 'val' if index < count * .8 else 'test'
            # Cycle independently inside each split: all timing bands and tempi
            # appear in every split, without sorting captures by accompaniment.
            local = index if split == 'train' else index - int(count * (.6 if split == 'val' else .8))
            context = NEGATIVES[local % len(NEGATIVES)] if kind == 'negative' else kind
            band = ('close', 'close', 'small', 'wide')[local % 4]
            offset = {'close': (-.010, 0., .010)[local % 3],
                      'small': (-.030, .030)[(local // 4) % 2],
                      'wide': (-.075, .075)[(local // 4) % 2]}[band]
            row = dict(id=f'{kind}-{index+1:03d}', kind=kind, context=context,
                       split=split, bpm=(80, 100, 120)[local % 3],
                       timing_band=band, acoustic_offset_target_s=offset,
                       duration_s=9., single=kind == 'bass_only' and local % 2 == 0,
                       # A deliberately omitted kick prevents rhythm shortcuts.
                       omit_kick=1 if kind != 'bass_only' and local % 5 == 4 else None)
            rows.append(row)
    random.Random(73001).shuffle(rows)
    assert Counter(r['kind'] for r in rows) == COUNTS
    assert Counter(r['split'] for r in rows) == {'train': 180, 'val': 60, 'test': 60}
    return rows


def schedule(row, start, offsets):
    """Desired SOUND grid + independently measured command leads.

    Offsets map instrument to command/bottom-reference -> acoustic onset lag.
    These locate sounds; they are never exported as acoustic labels.
    """
    values=[item for value in offsets.values() for item in (value.values() if isinstance(value,dict) else [value])]
    if any(not math.isfinite(float(v)) or abs(v) > .5 for v in values):
        raise ValueError('Invalid acoustic scheduling offsets')
    def lag(instrument, index):
        value=offsets.get(instrument,0.)
        if isinstance(value,dict):value=value['first' if index==0 else str(row['bpm'])]
        return float(value)
    beat = 60. / row['bpm']
    grid = [start + 2. + i * beat for i in range(1 if row['single'] else row.get('hits',4))]
    context = row['context'].split('_')
    events = []
    for i, at in enumerate(grid):
        if 'bass' in context and i != row['omit_kick']:
            events.append(dict(instrument='bass', command='K', at=at-lag('bass',i), sound_target=at))
        for instrument in ('ride', 'snare', 'hihat'):
            if instrument not in context or (instrument in ('snare', 'hihat') and i % 2 != 1):
                continue
            sound = at + row['acoustic_offset_target_s']
            command = sound - lag(instrument,i)
            events.append(dict(instrument=instrument, command='B' if instrument == 'hihat' else 'strike',
                               at=command, sound_target=sound))
            if instrument == 'hihat':
                events.append(dict(instrument=instrument, command='O', at=command+beat, sound_target=None))
    return sorted(events, key=lambda e: (e['at'], e['instrument']))


def validate_times(times, minimum=.5):
    times = tuple(float(t) for t in times)
    if not times or len(times) > 64 or not all(math.isfinite(t) for t in times):
        raise ValueError('Finite sequence requires 1..64 finite deadlines')
    if any(b-a < minimum-1e-9 for a,b in zip(times, times[1:])):
        raise ValueError('Finite sequence deadlines are unordered or too close')
    return times


class FiniteGrid:
    def __init__(self, times):
        self.times = tuple(times)
        self.index = 0
    @property
    def at(self): return self.times[self.index] if self.index < len(self.times) else float('inf')
    @property
    def beat(self): return self.index % 4 + 1
    @property
    def measure(self): return self.index // 4
    @property
    def done(self): return self.index >= len(self.times)
    def advance(self): self.index += 1
