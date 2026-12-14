"""Shared offline experiment contracts. No device or robot interfaces."""
from pathlib import Path
import os, sys, json, hashlib, time
import numpy as np
import torch
import soundfile as sf
from scipy.signal import resample_poly
from scipy.ndimage import maximum_filter1d
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
X5 = ROOT.parent / 'X5'
SR = 16000
HOP = 80
DT = HOP / SR
LABELS = ['cymbal_hit', 'hihat_close', 'snare_hit', 'bass_hit']
REGISTRY = [dict(label=k, instrument=i, role='onset') for k,i in
            zip(LABELS, ['ride','hihat','snare','bass'])] + [
    dict(label='hihat_partial', instrument='hihat', role='auxiliary_weak_activity')]

def read(p): return json.loads(Path(p).read_text())
def json_scalar(value):
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,np.ndarray):return value.tolist()
    raise TypeError('Not a JSON value: '+type(value).__name__)
def save(p, obj):
    p=Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    tmp=p.with_name(p.name+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False,default=json_scalar)+'\n'); tmp.replace(p)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()
def path(p):
    p=Path(p); return p if p.is_absolute() else ROOT/p
def audio(p):
    x,sr=sf.read(p,dtype='float32',always_2d=True); x=x.mean(axis=1)
    if sr!=SR:
        import math
        g=math.gcd(sr,SR); x=resample_poly(x,SR//g,sr//g).astype('float32')
    return x
def guard(event,args):
    if event=='open' and args and isinstance(args[0],(str,bytes)):
        p=os.fsdecode(args[0])
        if p.startswith(('/dev/snd','/dev/video','/dev/ttyUSB','/dev/ttyACM','/dev/serial','/dev/bus/usb')):
            raise RuntimeError('Hardware access forbidden: '+p)
    if event=='socket.__new__' and len(args)>1 and args[1]==29:
        raise RuntimeError('CAN forbidden')
def initialize(threads=2):
    sys.dont_write_bytecode=True
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    sys.addaudithook(guard)
    torch.manual_seed(0); np.random.seed(0)
def match(truth, pred, tolerance=.025):
    truth=np.asarray(truth); pred=np.asarray(pred)
    pairs=[]
    if len(truth) and len(pred):
        distance=abs(truth[:,None]-pred[None,:])
        cost=np.where(distance<=tolerance, distance, 1000.)
        ii,jj=linear_sum_assignment(cost)
        pairs=[(int(i),int(j),float(pred[j]-truth[i])) for i,j in zip(ii,jj) if cost[i,j]<1000]
    return dict(tp=len(pairs),fp=len(pred)-len(pairs),fn=len(truth)-len(pairs),errors=[p[2] for p in pairs])
def summarize(parts, seconds=0, negative_seconds=0, negative_fp=0):
    tp=sum(p['tp'] for p in parts); fp=sum(p['fp'] for p in parts); fn=sum(p['fn'] for p in parts)
    err=np.asarray([e for p in parts for e in p['errors']]); ae=abs(err)
    return dict(tp=tp,fp=fp,fn=fn,precision=tp/(tp+fp) if tp+fp else 1.,
                recall=tp/(tp+fn) if tp+fn else 0.,
                f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,
                f05=1.25*tp/(1.25*tp+fp+.25*fn) if tp+fp+fn else 0.,
                utility=(tp-8*fp)/max(1,tp+fn),
                mae_ms=float(ae.mean()*1000) if len(ae) else None,
                bias_ms=float(err.mean()*1000) if len(err) else None,
                p95_ms=float(np.quantile(ae,.95)*1000) if len(ae) else None,
                seconds=seconds,negative_seconds=negative_seconds,negative_fp=negative_fp,
                negative_fp_per_hour=negative_fp*3600/negative_seconds if negative_seconds else None)
def peak_candidates(prob, gap=.08):
    # Bounded +/- gap local maximum. Unlike global greedy NMS this cannot
    # change when arbitrarily distant future peaks arrive. Equal plateaus
    # select their leading edge, not an arbitrarily late midpoint.
    p=np.asarray(prob,dtype=float);radius=max(1,round(gap/DT))
    maximum=maximum_filter1d(p,2*radius+1,mode='constant',cval=-1.)
    idx=np.flatnonzero((p>=maximum)&(p>np.r_[-1.,p[:-1]]))
    keep=[]
    for i in idx:
        if not keep or i-keep[-1]>=radius:keep.append(int(i))
    idx=np.asarray(keep,dtype=int)
    return idx*DT,p[idx]
def peaks(prob, threshold, gap=.08):
    t,s=peak_candidates(prob,gap);return t[s>=threshold]
def evaluate(rows, predictions, thresholds, tolerance=.025):
    result={}
    for j,k in enumerate(LABELS):
        parts=[]; secs=neg=0.; nfp=0; positive_only=[]
        for r in rows:
            times=peaks(predictions[r['id']][:,j],thresholds[j]); times=times[times<r['duration']]
            truth=r['events'][k]
            if r['coverage'][k]:
                m=match(truth,times,tolerance); parts.append(m); secs+=r['duration']
                if not truth: neg+=r['duration']; nfp+=m['fp']
            elif truth:
                positive_only.append(match(truth,times,tolerance))
        result[k]=summarize(parts,secs,neg,nfp)
        result[k]['positive_only_references']=sum(p['tp']+p['fn'] for p in positive_only)
        result[k]['positive_only_matched']=sum(p['tp'] for p in positive_only)
    result['macro_utility']=float(np.mean([result[k]['utility'] for k in LABELS]))
    return result
def calibrate(rows, predictions,zero_fp=False):
    thresholds=[]; choices=[]
    for j,k in enumerate(LABELS):
        best=None
        candidates={r['id']:peak_candidates(predictions[r['id']][:,j]) for r in rows if r['coverage'][k]}
        for th in np.r_[np.arange(.05,.951,.025),.97,.98,.99,.995,.999,1.00001]:
            parts=[]
            for r in rows:
                if r['coverage'][k]:
                    tt,ss=candidates[r['id']];tt=tt[(ss>=th)&(tt<r['duration'])]
                    parts.append(match(r['events'][k],tt))
            s=summarize(parts)
            if zero_fp and s['fp']:continue
            rank=(s['utility'],s['precision'],s['recall'],-(s['mae_ms'] or 999),float(th))
            if best is None or rank>best[0]: best=(rank,float(th),s)
        thresholds.append(best[1]); choices.append(best[2])
    return thresholds,evaluate(rows,predictions,thresholds)
