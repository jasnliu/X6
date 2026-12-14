"""Fixed, finite-context audio frontend; all derived files are experiment-local."""
import argparse, math, random
import torch.nn.functional as F
import torchaudio
from common import *

class Frontend(torch.nn.Module):
    n_fft=512
    lookahead_samples=256
    def __init__(self):
        super().__init__()
        self.register_buffer('window',torch.hann_window(400))
        self.register_buffer('mel',torchaudio.functional.melscale_fbanks(257,20.,7800.,64,SR,norm='slaney',mel_scale='slaney').T)
    def forward(self,x):
        if x.ndim==1:x=x[None]
        # Exact absolute sample grid, no clip-normalization or time pooling.
        x=F.pad(x,(256,256))
        z=torch.stft(x,n_fft=512,hop_length=HOP,win_length=400,
                     window=self.window,center=False,return_complex=True).abs().square()
        mel=torch.matmul(self.mel,z).clamp_min(1e-9)
        logmel=mel.log()
        flux=(logmel-F.pad(logmel[...,:-1],(1,0),mode='replicate')).clamp_min(0)
        return torch.stack(((logmel+10)/5,flux/5),dim=1)

def load_feature(r):
    c=torch.load(HERE/'features'/f"{r['id']}.pt",weights_only=True)
    if c['sha256']!=r['wav_sha256']:raise ValueError('Stale feature cache: '+r['id'])
    return c['x']

def mixture_rows(split,count):
    rows=[r for r in read(HERE/'manifest.json')['records'] if r['split']==split]
    pools={k:[r for r in rows if r['events'][k] and
              sum(bool(r['events'][z]) for z in LABELS)==1 and r['partial_weak']!=1
              and (k!='bass_hit' or r.get('context')=='bass_only')]
           for k in LABELS}
    rng=random.Random(9137+['train','val','test'].index(split))
    keys=[k for k in LABELS if pools[k]]
    out=[];frontend=Frontend().eval()
    for i in range(count):
        classes=rng.sample(keys, min(len(keys),rng.choices([2,3,4],[.7,.2,.1])[0]))
        parents=[rng.choice(pools[k]) for k in classes]
        length=SR*6;mix=np.zeros(length,dtype='float32');events={k:[] for k in LABELS};recipe=[]
        target=rng.uniform(1.1,3.0)
        for j,(r,k) in enumerate(zip(parents,classes)):
            x=audio(r['wav']); source_event=rng.choice(r['events'][k])
            at=target+(rng.choice([0.,-.12,-.03,.03,.12,.4]) if j else 0.)
            shift=round((at-source_event)*SR)
            ii=round(source_event*SR);rms=float(np.sqrt(np.mean(x[ii:ii+1280]**2)+1e-10))
            level=rng.uniform(-12.,3.) if j else 0.
            gain=.025/max(rms,1e-5)*10**(level/20)
            src=max(0,-shift); dst=max(0,shift);n=min(len(x)-src,length-dst)
            if n>0:mix[dst:dst+n]+=x[src:src+n]*gain
            for key in LABELS:
                events[key]+=[t+shift/SR for t in r['events'][key] if 0<=t+shift/SR<6]
            recipe.append(dict(parent=r['id'],sha256=r['wav_sha256'],shift_samples=shift,gain=gain))
        peak=float(abs(mix).max());attenuation=min(1.,.9/max(peak,1e-6));mix*=attenuation
        rid=f'mix_{split}_{i:04d}'
        wave=HERE/'mixtures'/f'{rid}.wav';wave.parent.mkdir(exist_ok=True)
        sf.write(wave,mix,SR,subtype='FLOAT')
        r=dict(id=rid,wav=str(wave),wav_sha256=sha(wave),duration=6.,split=split,
               events={k:sorted(v) for k,v in events.items()},
               coverage={k:all(p['coverage'][k] for p in parents) for k in LABELS},
               origin='synthetic',parents=[p['id'] for p in parents],recipe=recipe,
               partial_weak=None,attenuation=attenuation)
        # The source category is an explicit isolated-instrument selection, but
        # do not infer exhaustive absence for any unknown source annotation.
        torch.save(dict(x=frontend(torch.from_numpy(mix))[0],sha256=r['wav_sha256']),HERE/'features'/f'{rid}.pt')
        out.append(r)
    return out

def prepare(splits,manifest=None,no_mixtures=False):
    (HERE/'features').mkdir(exist_ok=True)
    frontend=Frontend().eval()
    manifest=Path(manifest) if manifest else HERE/'manifest.json'
    rows=read(manifest)['records']
    for n,r in enumerate(rows):
        if r['split'] not in splits:continue
        p=HERE/'features'/f"{r['id']}.pt"
        if p.exists():
            load_feature(r) # Never silently reuse a cache for changed audio.
            continue
        with torch.inference_mode():x=frontend(torch.from_numpy(audio(r['wav'])))[0]
        torch.save(dict(x=x,sha256=r['wav_sha256']),p)
        if n%40==0:print('features',n,r['id'],tuple(x.shape),flush=True)
    if no_mixtures:return
    if manifest.resolve()!=(HERE/'manifest.json').resolve():
        raise ValueError('Custom manifests: use --no-mixtures; supply separately labeled TRAIN mixtures explicitly.')
    for split in splits:
        if split=='audit':continue
        p=HERE/f'mixtures_{split}.json'
        if not p.exists():save(p,mixture_rows(split,{'train':256,'val':48,'test':80}[split]))

if __name__=='__main__':
    initialize()
    p=argparse.ArgumentParser();p.add_argument('--splits',nargs='+',default=['train','val'])
    p.add_argument('--manifest');p.add_argument('--no-mixtures',action='store_true');a=p.parse_args()
    prepare(a.splits,a.manifest,a.no_mixtures)
