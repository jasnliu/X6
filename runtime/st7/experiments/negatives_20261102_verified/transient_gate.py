"""Phase 2: physical attack/decay evidence, independent of neural confidence.

Introduced AFTER the original frozen models failed procedural noise tests.
No weights are changed. All phase-2 results must disclose this development use.
This is not a guarantee against arbitrary acoustically drum-like interference.
"""
from common import *
from scipy.ndimage import median_filter,uniform_filter1d,maximum_filter1d

ATTACK_DB=[3.,3.,3.,6.]
DECAY_DB=[1.,1.,2.,3.]

@torch.inference_mode()
def powers(wave):
    x=torch.as_tensor(wave,dtype=torch.float32)
    z=torch.stft(torch.nn.functional.pad(x,(256,256)),512,HOP,400,torch.hann_window(400),
                 center=False,return_complex=True).abs().square().numpy()
    f=np.fft.rfftfreq(512,1/SR)
    # Broad bands give noise averaging; very narrow spectral bins would provide
    # spurious novelty even on perfectly stationary random noise.
    bands=[(1000,7800),(1000,7800),(250,7800),(40,250)]
    return np.stack([z[(f>=lo)&(f<hi)].sum(0) for lo,hi in bands])

def shifted(x,offset):
    index=np.clip(np.arange(x.shape[-1])+offset,0,x.shape[-1]-1)
    return x[...,index]

def evidence(wave):
    p=powers(wave)+1e-10
    # Median of past ~170 ms, ending ~30 ms before the candidate onset.
    before=shifted(median_filter(p,size=(1,35),mode='nearest'),-23)
    # Smoothed peak over the first ~30 ms; no single-sample spike statistics.
    smooth=uniform_filter1d(p,size=5,axis=-1,mode='nearest')
    attack=shifted(maximum_filter1d(smooth,size=7,axis=-1,mode='nearest'),3)
    # Median 100..300 ms after onset distinguishes decay from sustained hiss.
    after=shifted(median_filter(p,size=(1,41),mode='nearest'),40)
    return np.stack((10*np.log10(attack/before),10*np.log10(attack/after)),axis=-1)

def accepts(ev,curve,attack_db=ATTACK_DB,decay_db=DECAY_DB):
    j=LABELS.index(ev['label']);i=int(np.clip(round(ev['time']/DT),0,curve.shape[1]-1))
    # One location must satisfy both constraints; do not mix independent maxima.
    lo=max(0,i-2);hi=min(curve.shape[1],i+3)
    pair=curve[j,lo:hi];margin=np.minimum(pair[:,0]-attack_db[j],pair[:,1]-decay_db[j]);best=int(np.argmax(margin))
    return bool(margin[best]>=0),dict(attack_db=float(pair[best,0]),decay_db=float(pair[best,1]),
        required_attack_db=attack_db[j],required_decay_db=decay_db[j])

def filter_events(wave,events):
    # Real zero/silent prehistory matches the incremental wrapper. A 350 ms
    # future window fits within all retained neural/legacy notification delays.
    pad=SR;curve=evidence(np.r_[np.zeros(pad,dtype='float32'),wave,np.zeros(pad,dtype='float32')])
    accepted=[];rejected=[]
    for e in events:
        ok,why=accepts(e|dict(time=e['time']+1),curve)
        (accepted if ok else rejected).append(e|dict(transient_gate=why))
    return accepted,rejected
