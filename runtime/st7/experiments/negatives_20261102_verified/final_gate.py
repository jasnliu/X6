"""Small per-instrument novelty gate selected from phase-2 VAL checks.

Ride/hi-hat/snare use adaptive flux and broad-noise flatness rejection. Bass uses
band-limited physical rise/decay, which preserved all accepted VAL bass hits.
No beat schedule, motor command, classifier probability refit or timestamp shift.
"""
from common import *
import adaptive_gate as adaptive
import transient_gate as physical

MIN_Z=[5.,3.,5.,6.]
MAX_FLAT=[.85,.85,.85,.95]
LOOKAHEAD=.35
HISTORY=.4

def evidence(wave):return dict(adaptive=adaptive.evidence(wave),physical=physical.evidence(wave))

def accepts(ev,curve):
    if ev['label']=='bass_hit':
        ok,why=physical.accepts(ev,curve['physical']);return ok,why|dict(kind='band_limited_rise_decay')
    ok,why=adaptive.accepts(ev,curve['adaptive'],MIN_Z,MAX_FLAT)
    return ok,why|dict(kind='adaptive_flux_and_flatness')

def filter_events(wave,events):
    curve=evidence(np.r_[np.zeros(SR,dtype='float32'),wave,np.zeros(SR,dtype='float32')]);accepted=[];rejected=[]
    for e in events:
        ok,why=accepts(e|dict(time=e['time']+1),curve)
        (accepted if ok else rejected).append(e|dict(transient_gate=why))
    return accepted,rejected
