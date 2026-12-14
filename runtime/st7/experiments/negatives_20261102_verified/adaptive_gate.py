"""Phase-2 alternative: adaptive spectral novelty plus broad-noise rejection.

No learned weights or expected beat times. Unlike the first rise/decay gate,
this permits a new ride attack on its own sustained ringing tail.
"""
from common import *
from features import Frontend
from scipy.ndimage import uniform_filter1d
from transient_gate import shifted

MIN_Z=[5.,5.,5.,6.]
MAX_FLAT=[.85,.85,.85,.95]

@torch.inference_mode()
def evidence(wave):
    front=Frontend();x=front(torch.as_tensor(wave,dtype=torch.float32))[0,0].numpy()
    power=np.exp(x*5-10)
    # Mel filters are area-normalized, so white broadband power is approximately
    # flat rather than artificially rising with filter bandwidth.
    peaks=front.mel.argmax(1).numpy()*SR/512
    groups=[(peaks>=1000),(peaks>=1000),(peaks>=250),(peaks>=40)&(peaks<=300)]
    future=shifted(uniform_filter1d(power,size=41,axis=-1,mode='nearest'),20)
    flux=np.maximum(0,np.log(power)-shifted(np.log(power),-3))
    curves=[]
    for select in groups:
        f=flux[select].mean(0)
        windows=np.lib.stride_tricks.sliding_window_view(np.pad(f,(55,0),mode='edge'),51)[:len(f)]
        med=np.median(windows,axis=-1);mad=np.median(abs(windows-med[:,None]),axis=-1)
        z=(f-med)/(1.4826*mad+.015)
        e=future[select]+1e-10
        flat=np.exp(np.log(e).mean(0))/e.mean(0)
        curves.append(np.stack((z,flat),axis=-1))
    return np.stack(curves)

def accepts(ev,curve,min_z=MIN_Z,max_flat=MAX_FLAT):
    j=LABELS.index(ev['label']);i=int(np.clip(round(ev['time']/DT),0,curve.shape[1]-1))
    lo=max(0,i-3);hi=min(curve.shape[1],i+7)
    pair=curve[j,lo:hi];margin=np.minimum(pair[:,0]-min_z[j],(max_flat[j]-pair[:,1])*20);best=int(np.argmax(margin))
    return bool(margin[best]>=0),dict(novelty_z=float(pair[best,0]),spectral_flatness=float(pair[best,1]),
        required_novelty_z=min_z[j],maximum_flatness=max_flat[j])

def filter_events(wave,events):
    curve=evidence(np.r_[np.zeros(SR,dtype='float32'),wave,np.zeros(SR,dtype='float32')]);accepted=[];rejected=[]
    for e in events:
        ok,why=accepts(e|dict(time=e['time']+1),curve)
        (accepted if ok else rejected).append(e|dict(transient_gate=why))
    return accepted,rejected
