"""Negative-retrained neural models with the preserved explicit novelty gate.

The retrained hi-hat specialist replaces (does not OR with) CNN hi-hat output.
Same inference policy as the historical four candidates; new versioned weights.
No microphone, robot or external service is opened.
"""
import argparse,sys,collections
sys.path.insert(0,str(__import__('pathlib').Path(__file__).resolve().parents[2]))
from common import *
from runtime import Detector as NeuralDetector
from final_gate import evidence,accepts
from cymbal_detector.config import load_config
from cymbal_detector.detector import CymbalDetector
from cymbal_detector.decoder import decode_probabilities

class LegacyHat:
    def __init__(self):
        config=load_config(ROOT/'models/hihat_neg_20261102_verified/config.yaml')
        self.model=CymbalDetector(config,ROOT/'models/hihat_neg_20261102_verified/best.pt')
        self.ring=np.zeros(2*SR,dtype='float32');self.start=0;self.total=2*SR
        # Prime at the end of the virtual two-second prehistory, exactly as
        # production's >=2 s warmup does; later updates are every 300 ms.
        self.next_update=2*SR;self.finalized=0.;self.last=-1e9

    @torch.inference_mode()
    def push(self,x):
        result=[]
        for i in range(0,len(x),1600):
            chunk=x[i:i+1600];self.ring=np.r_[self.ring,chunk];self.total+=len(chunk)
            while self.next_update<=self.total:
                end=self.next_update;start=max(0,end-6*SR)
                wave=self.ring[start-self.start:end-self.start]
                z=self.model.encoder(torch.from_numpy(wave)[None])
                p=torch.softmax(self.model.model(z),-1)[0,:,1].numpy()
                final=end/SR-.4
                for t,s in decode_probabilities(p,self.model.decoder,self.model.frame_hop_seconds):
                    t+=start/SR
                    if t<=self.finalized or t>final or t-self.last<self.model.decoder.min_gap_seconds:continue
                    self.last=t
                    result.append(dict(event='HIT',label='hihat_close',instrument='hihat',time=t-2.,score=float(s),
                        audio_available_time=end/SR-2.,availability_delay_seconds=end/SR-t,source_model='hihat_neg_20261102_verified'))
                self.finalized=final;self.next_update+=4800
            keep=max(0,((self.total-6*SR)//1600)*1600)
            if keep>self.start:self.ring=self.ring[keep-self.start:];self.start=keep
        return result

class GuardedDetector:
    def __init__(self,bundle):
        self.config=read(bundle)
        base=HERE/self.config['base_bundle'];self.neural=NeuralDetector(bundle=base)
        self.profiles=self.config.get('gate_profiles',{})
        for i in self.neural.event_indices:
            label=self.neural.registry[i]['label']
            if self.profiles.get(label,label) not in LABELS:
                raise ValueError('New onset label needs an explicit validated gate_profiles entry: '+label)
        if sha(base)!=self.config['base_bundle_sha256']:raise ValueError('Base bundle changed')
        for p,h in self.config['source_model_sha256'].items():
            if sha(path(p))!=h:raise ValueError('Legacy artifact changed: '+p)
        self.legacy=LegacyHat() if self.config['legacy_hat'] else None
        self.ring=np.zeros(2*SR,dtype='float32');self.start=0;self.total=2*SR
        self.rejected=collections.deque(maxlen=128);self.rejection_sink=None
        self.compute_seconds=0.;self.peak_buffer_samples=len(self.ring)
        self.hat_verifier_threshold=self.config.get('hat_verifier_threshold')
        self.hat_scores=collections.deque(maxlen=1400);self.pending_hats=[]
        if self.hat_verifier_threshold is not None:
            if self.legacy is None:raise ValueError('Hat verification requires the specialist')
            column=next(i for i,r in enumerate(self.neural.registry) if r['label']=='hihat_close')
            member=int(self.config['hat_verifier_member'])
            if member<0 or member>=len(self.neural.members):raise ValueError('Invalid hat verifier member')
            def record(first,members):
                self.hat_scores.extend((first+i,float(v)) for i,v in enumerate(members[member][:,column]))
            self.neural.member_score_sink=record

    def verify_hats(self,events):
        if self.hat_verifier_threshold is None:return events
        result=[e for e in events if e['label']!='hihat_close']
        self.pending_hats.extend(e for e in events if e['label']=='hihat_close' and e['time']>=0)
        now=self.total/SR-2.;pending=[]
        for e in self.pending_hats:
            if now<e['time']+.6-1e-9:pending.append(e);continue
            lo=int(np.ceil((e['time']-.04)/DT-1e-7));hi=int(np.floor((e['time']+.04)/DT+1e-7))
            if not self.hat_scores or self.hat_scores[-1][0]<hi:pending.append(e);continue
            if self.hat_scores[0][0]>lo:raise RuntimeError('Hi-hat verifier history discarded')
            score=max(s for f,s in self.hat_scores if lo<=f<=hi)
            event=e|dict(hihat_verifier_score=score,hihat_verifier_threshold=self.hat_verifier_threshold,
                         audio_available_time=now,availability_delay_seconds=now-e['time'])
            if score>=self.hat_verifier_threshold:result.append(event)
            else:
                event['rejection_reason']='independent_hi_hat_score_too_low';self.rejected.append(event)
                if self.rejection_sink is not None:self.rejection_sink(event)
        self.pending_hats=pending
        if len(pending)>64:raise RuntimeError('Hi-hat verification backlog')
        return result

    def push(self,x):
        x=np.asarray(x,dtype='float32')
        if x.ndim!=1 or not np.isfinite(x).all():raise ValueError('Expected finite mono samples')
        result=[]
        for i in range(0,len(x),1600):
            chunk=x[i:i+1600];self.ring=np.r_[self.ring,chunk];self.total+=len(chunk)
            self.peak_buffer_samples=max(self.peak_buffer_samples,len(self.ring))
            start_clock=time.perf_counter();events=self.neural.push(chunk)
            if self.legacy is not None:
                events=[e for e in events if e['label']!='hihat_close']+self.legacy.push(chunk)
            events=self.verify_hats(events)
            for e in events:
                if e['time']<0:continue
                center=round((e['time']+2)*SR);lo=center-round(.4*SR);hi=center+round(.4*SR)
                if lo<self.start:raise RuntimeError('Gate context discarded')
                if hi>self.total:raise RuntimeError('Gate future unavailable')
                wave=self.ring[lo-self.start:hi-self.start]
                curve=evidence(wave);ok,why=accepts(e|dict(time=.4,label=self.profiles.get(e['label'],e['label'])),curve)
                e=e|dict(transient_gate=why)
                if self.legacy is not None:
                    # Weak CNN partial-identity evidence failed an external full-
                    # close audit; do not present it as authoritative hat state.
                    e.pop('hihat_partial_score',None)
                if ok:result.append(e)
                else:
                    self.rejected.append(e)
                    if self.rejection_sink is not None:self.rejection_sink(e)
            self.compute_seconds+=time.perf_counter()-start_clock
            keep=max(0,((self.total-6*SR)//1600)*1600)
            if keep>self.start:self.ring=self.ring[keep-self.start:];self.start=keep
        return sorted(result,key=lambda e:(e['time'],e['label']))

    def finish(self):return self.push(np.zeros(SR,dtype='float32'))

def replay(wave,bundle,block=1600):
    d=GuardedDetector(bundle);start=time.perf_counter();events=[];rejected=[0];duration=len(wave)/SR
    def count(e):
        if 0<=e['time']<duration:rejected[0]+=1
    d.rejection_sink=count
    for i in range(0,len(wave),block):events+=d.push(wave[i:i+block])
    events+=d.finish();duration=len(wave)/SR
    events=[e for e in events if 0<=e['time']<duration]
    return events,dict(duration=duration,wall_seconds=time.perf_counter()-start,inference_seconds=d.compute_seconds,
        real_time_factor=d.compute_seconds/max(duration,.001),max_raw_buffer_samples=d.peak_buffer_samples,
        nominal_max_availability_delay=.7 if d.legacy else d.neural.lookahead+.1,
        rejected_events=rejected[0],hardware_used=False)

if __name__=='__main__':
    initialize(2);p=argparse.ArgumentParser(description=__doc__);p.add_argument('--bundle',required=True);p.add_argument('wav');p.add_argument('--block',type=int,default=1600);p.add_argument('--output');a=p.parse_args()
    ev,rt=replay(audio(a.wav),a.bundle,a.block);result=dict(events=ev,runtime=rt)
    if a.output:save(a.output,result)
    else:print(json.dumps(result,indent=2,default=json_scalar))
