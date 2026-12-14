"""Pretrained semantic features from FIXED one-second windows, not whole clips."""
import argparse,sys
sys.path.insert(0,str(__import__('pathlib').Path(__file__).resolve().parents[2]))
import torch.nn.functional as F
from common import *
from cymbal_detector.encoder import FrozenAudioEncoder

STRIDE=1600
HALF=8000

def encoder():
    return FrozenAudioEncoder(ROOT/'assets/fmn06_strong.pt',
        'a8dca404451b23a99f60b08ff16df286c8a7bd1a2ecfc901ac8ad1df0f296c5b').eval()

@torch.inference_mode()
def semantic(x,net):
    x=torch.as_tensor(x);pad=F.pad(x,(HALF,HALF+STRIDE))
    patches=pad.unfold(0,2*HALF,STRIDE)
    out=[]
    for batch in patches.split(16):
        z=net(batch)
        # The central semantic frame has a fixed, bounded context. Retain the
        # high-resolution local frontend separately for onset placement.
        out.append(z[:,50,:576].clone())
    return torch.cat(out)

def interpolate(s,start,length):
    # Explicit global 100 ms anchor grid; do not stretch features to file length.
    position=(torch.arange(length)+start)/20
    lo=torch.floor(position).long().clamp(0,len(s)-1)
    hi=(lo+1).clamp(0,len(s)-1);frac=(position-torch.floor(position)).clamp(0,1)[:,None]
    return ((1-frac)*s[lo]+frac*s[hi]).T.reshape(9,64,length)

def prepare(splits,manifest=None):
    out=HERE/'semantic';out.mkdir(exist_ok=True);net=encoder()
    manifest=Path(manifest) if manifest else HERE/'manifest.json'
    rows=read(manifest)['records']
    for s in splits:
        p=HERE/f'mixtures_{s}.json'
        if p.exists() and manifest.resolve()==(HERE/'manifest.json').resolve():rows+=read(p)
    for i,r in enumerate(rows):
        if r['split'] not in splits:continue
        p=out/f"{r['id']}.pt"
        if not p.exists():torch.save(dict(s=semantic(audio(r['wav']),net),sha256=r['wav_sha256'],window_samples=16000,stride=STRIDE),p)
        elif torch.load(p,weights_only=True)['sha256']!=r['wav_sha256']:raise ValueError('Stale semantic cache: '+r['id'])
        if i%40==0:print('fixed semantic',i,r['id'],flush=True)

if __name__=='__main__':
    initialize(2);p=argparse.ArgumentParser();p.add_argument('--splits',nargs='+',default=['train','val']);p.add_argument('--manifest');a=p.parse_args();prepare(a.splits,a.manifest)
