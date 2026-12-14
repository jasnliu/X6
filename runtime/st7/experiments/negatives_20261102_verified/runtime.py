"""Offline-only candidate runtime and genuine incremental saved-audio replay.

No microphone/robot adapter is included. Timestamps are input sample positions.
The same incremental interface can later receive captured blocks without model
changes, but hardware integration/deployment is deliberately outside this study.
"""
import argparse,math,time
import torch.nn.functional as F
from common import *
from features import Frontend
from features_hybrid import encoder as semantic_encoder,interpolate,HALF,STRIDE
from networks import load_model

class Detector:
    def __init__(self,checkpoint=None,bundle=None):
        self.bundle=read(bundle) if bundle else dict(members=[str(checkpoint)],combine='mean')
        if self.bundle.get('combine','mean') not in ['mean','min','per_class']:raise ValueError('Unknown ensemble combination')
        if not self.bundle['members']:raise ValueError('Empty ensemble')
        self.members=[];registries=[]
        for p in self.bundle['members']:
            expected=self.bundle.get('member_sha256',{}).get(p)
            p=Path(p);p=p if p.is_absolute() else HERE/p
            if expected is not None and sha(p)!=expected:raise ValueError('Bundle checkpoint checksum mismatch: '+str(p))
            model,ck=load_model(p);self.members.append((model,ck));registries.append(ck['registry'])
        if any(r!=registries[0] for r in registries):raise ValueError('Incompatible label registries')
        self.registry=registries[0]
        if len({m['label'] for m in self.registry})!=len(self.registry):raise ValueError('Duplicate registry labels')
        self.event_indices=[i for i,m in enumerate(self.registry) if m['role']=='onset']
        self.partial_index=next((i for i,m in enumerate(self.registry) if m['label']=='hihat_partial'),None)
        self.thresholds=self.bundle.get('thresholds',self.members[0][1]['thresholds'])
        if len(self.thresholds)!=len(self.event_indices):raise ValueError('Threshold/registry mismatch')
        if not np.isfinite(self.thresholds).all() or min(self.thresholds)<0:raise ValueError('Invalid thresholds')
        if self.bundle.get('combine')=='per_class':
            mapping=self.bundle.get('class_members',[])
            if len(mapping)!=len(self.registry) or any(i<0 or i>=len(self.members) for i in mapping):raise ValueError('Invalid per-class member mapping')
        self.hybrid=any(m.args['family']=='hybrid' for m,_ in self.members)
        self.front=Frontend().eval();self.semantic=semantic_encoder() if self.hybrid else None
        self.lookahead=max(m.context_frames*DT+(.6 if m.args['family']=='hybrid' else .016) for m,_ in self.members)+.08
        self.prefix=2*SR
        self.ring=np.zeros(self.prefix,dtype='float32');self.start=0;self.total=self.prefix
        self.next_update=self.prefix+STRIDE;self.finalized=self.prefix//HOP-1
        self.anchors={};self.last_anchor=-1;self.last_emitted=[-1e9]*len(self.event_indices)
        self.compute_seconds=0.;self.updates=0;self.peak_buffer_samples=len(self.ring)
        self.last_probabilities=None
        self.score_sink=None
        self.member_score_sink=None
        self.member_probabilities=None
        self.partial_max_score=0.

    def _slice(self,start,end):
        lo=max(start,self.start);hi=min(end,self.total)
        if start>=0 and start<self.start:raise RuntimeError('Required context already discarded')
        x=self.ring[max(0,lo-self.start):max(0,hi-self.start)]
        return np.pad(x,(max(0,lo-start),max(0,end-hi))).astype('float32',copy=False)

    @torch.inference_mode()
    def _scores(self,end):
        start=max(0,((end-4*SR)//STRIDE)*STRIDE)
        x=self.front(torch.from_numpy(self._slice(start,end)))[0]
        if self.hybrid:
            latest=(end-HALF)//STRIDE
            needed=list(range(self.last_anchor+1,latest+1))
            for begin in range(0,len(needed),16):
                batch_ids=needed[begin:begin+16]
                batch=torch.from_numpy(np.stack([self._slice(i*STRIDE-HALF,i*STRIDE+HALF) for i in batch_ids]))
                z=self.semantic(batch)[:,50,:576]
                for i,v in zip(batch_ids,z):self.anchors[i]=v.clone()
            self.last_anchor=latest
            first=start//STRIDE;last=end//STRIDE+1
            s=torch.stack([self.anchors[min(i,latest)] for i in range(first,last+1)])
            hx=torch.cat((x,interpolate(s,0,x.shape[-1])))
        outputs=[]
        for model,_ in self.members:
            inp=hx if model.args['family']=='hybrid' else x
            outputs.append(torch.sigmoid(model(inp[None]))[0].numpy())
        if self.bundle.get('combine')=='min':p=np.min(outputs,axis=0)
        elif self.bundle.get('combine')=='per_class':
            p=outputs[0].copy()
            for j,which in enumerate(self.bundle['class_members']):p[:,j]=outputs[which][:,j]
        else:p=np.mean(outputs,axis=0)
        if self.member_score_sink is not None:self.member_probabilities=outputs
        return start,p

    def push(self,samples):
        x=np.asarray(samples,dtype='float32')
        if x.ndim!=1 or not np.isfinite(x).all():raise ValueError('Expected finite mono samples')
        # Bound ingestion too: a whole-file caller must not force unbounded ring.
        result=[]
        for pos in range(0,len(x),STRIDE):
            chunk=x[pos:pos+STRIDE]
            self.ring=np.r_[self.ring,chunk];self.total+=len(chunk)
            self.peak_buffer_samples=max(self.peak_buffer_samples,len(self.ring))
            while self.next_update<=self.total:
                end=self.next_update;t0=time.perf_counter();start,p=self._scores(end)
                self.compute_seconds+=time.perf_counter()-t0;self.updates+=1
                finalized=max(self.finalized,math.floor((end-self.lookahead*SR)/HOP+1e-7))
                if self.partial_index is not None and finalized>self.finalized:
                    lo=self.finalized+1-start//HOP;hi=finalized-start//HOP+1
                    self.partial_max_score=max(self.partial_max_score,float(np.max(p[lo:hi,self.partial_index])))
                if (self.score_sink is not None or self.member_score_sink is not None) and finalized>self.finalized:
                    first=self.finalized+1;lo=first-start//HOP;hi=finalized-start//HOP+1
                    if lo<0 or hi>len(p):raise RuntimeError('Invalid finalization context')
                    if self.score_sink is not None:self.score_sink(first-self.prefix//HOP,p[lo:hi].copy())
                    if self.member_score_sink is not None:
                        self.member_score_sink(first-self.prefix//HOP,[q[lo:hi] for q in self.member_probabilities])
                for j,output_index in enumerate(self.event_indices):
                    meta=self.registry[output_index]
                    times,scores=peak_candidates(p[:,output_index])
                    for t,score in zip(times,scores):
                        frame=round(t/DT)+start//HOP
                        if score<self.thresholds[j] or not self.finalized<frame<=finalized:continue
                        global_time=frame*DT
                        if global_time-self.last_emitted[j]<.08-1e-8:continue
                        self.last_emitted[j]=global_time
                        result.append(dict(event='HIT',instrument=meta['instrument'],label=meta['label'],
                            time=round(global_time-self.prefix/SR,6),score=float(score),
                            audio_available_time=(end-self.prefix)/SR,
                            availability_delay_seconds=end/SR-global_time,
                            hihat_partial_score=float(p[round(t/DT),self.partial_index]) if self.partial_index is not None else None))
                self.finalized=finalized;self.next_update+=STRIDE
                self.last_probabilities=(start,p)
            keep=max(0,((self.total-6*SR)//STRIDE)*STRIDE)
            if keep>self.start:self.ring=self.ring[keep-self.start:];self.start=keep
            if self.hybrid:
                for k in list(self.anchors):
                    if k*STRIDE<self.start-HALF:self.anchors.pop(k)
        return sorted(result,key=lambda e:(e['time'],e['label']))

    def finish(self):return self.push(np.zeros(math.ceil((self.lookahead+.2)*SR),dtype='float32'))

def replay(wave,checkpoint=None,bundle=None,block=1600):
    d=Detector(checkpoint,bundle);out=[];start=time.perf_counter()
    partial=[0.]
    def record_partial(first,p):
        stop=min(len(p),len(wave)//HOP+1-first)
        if d.partial_index is not None and stop>0:
            partial[0]=max(partial[0],float(np.max(p[:stop,d.partial_index])))
    d.score_sink=record_partial
    for i in range(0,len(wave),block):out+=d.push(wave[i:i+block])
    out+=d.finish();duration=len(wave)/SR
    out=[e for e in out if 0<=e['time']<duration]
    return out,dict(duration=duration,wall_seconds=time.perf_counter()-start,
                    inference_seconds=d.compute_seconds,real_time_factor=d.compute_seconds/max(duration,.001),
                    bounded_lookahead_seconds=d.lookahead,update_seconds=.1,
                    nominal_max_availability_delay=d.lookahead+.1,
                    max_raw_buffer_samples=d.peak_buffer_samples,updates=d.updates,
                    partial_weak_max_score=partial[0],
                    partial_weak_threshold=d.bundle.get('partial_threshold'),
                    partial_is_beat_event=False)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group(required=True);g.add_argument('--checkpoint');g.add_argument('--bundle')
    p.add_argument('wav');p.add_argument('--block',type=int,default=1600);p.add_argument('--output')
    a=p.parse_args();initialize(2)
    ev,timing=replay(audio(a.wav),a.checkpoint,a.bundle,a.block)
    result=dict(events=ev,runtime=timing,hardware_used=False)
    if a.output:save(a.output,result)
    else:print(json.dumps(result,indent=2))
