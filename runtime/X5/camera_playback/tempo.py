"""Beat timing only: never scale calibration, paths or individual motor strokes."""
import math

DEFAULT_BPM = 100.0
SYNC_BPM = 80.0
SYNC_PERIOD = 60.0 / SYNC_BPM
MIN_BPM = 20.0
MAX_BPM = 180.0
# Engineering estimate, not a physical safety/success guarantee. The default
# triplet ride gap is 20/BPM seconds; the existing partial rebound alone takes 110 ms,
# before allowing for the next downstroke/catch and real feedback overhead.
ESTIMATED_PRACTICAL_MAX_BPM = 120.0

CONTINUOUS_WAIT_PHASE = 'SWING STRIKE WAITING'
CONTINUOUS_OUT_PHASE = 'SWING STRIKE MOVING OUT'
CONTINUOUS_RETURN_PHASE = 'SWING STRIKE RETURNING'


def parse_bpm(value):
    try:
        bpm = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f'Enter a BPM from {MIN_BPM:g} to {MAX_BPM:g}') from None
    if isinstance(value, bool) or not math.isfinite(bpm) or not MIN_BPM <= bpm <= MAX_BPM:
        raise ValueError(f'Enter a finite BPM from {MIN_BPM:g} to {MAX_BPM:g}')
    return bpm


def swing_events(bpm=DEFAULT_BPM, swing=2/3):
    """Ride on all four quarters plus the selected offbeat after 2 and 4."""
    period = 60.0 / parse_bpm(bpm)
    if not math.isfinite(swing) or not .5 <= swing <= .75:
        raise ValueError('Swing must be 50–75% (1:1 to 3:1)')
    long = period * swing
    short = period - long
    return (
        ('beat 1', True, period),
        ('beat 2', True, long),
        ('extra after beat 2', False, short),
        ('beat 3', True, period),
        ('beat 4', True, long),
        ('extra after beat 4', False, short),
    )
