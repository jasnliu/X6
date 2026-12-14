"""Small, extensible finite-context neural alternatives."""
import torch
from torch import nn

class TimeNorm(nn.Module):
    def __init__(self,width):super().__init__();self.norm=nn.LayerNorm(width)
    def forward(self,x):return self.norm(x.transpose(1,2)).transpose(1,2)

class Block(nn.Module):
    def __init__(self,width,dilation,dropout):
        super().__init__()
        self.net=nn.Sequential(nn.Conv1d(width,width,5,padding=2*dilation,dilation=dilation,groups=width),
                               TimeNorm(width),nn.SiLU(),nn.Conv1d(width,width,1),nn.Dropout(dropout))
    def forward(self,x):return x+self.net(x)

class OnsetNet(nn.Module):
    def __init__(self,family='tcn',width=64,dilations=(1,2,4,8),outputs=5,dropout=.1):
        super().__init__()
        self.args=dict(family=family,width=width,dilations=list(dilations),outputs=outputs,dropout=dropout)
        if family=='cnn':
            self.spectral=nn.Sequential(nn.Conv2d(2,12,(5,3),padding=(2,1)),nn.SiLU(),nn.AvgPool2d((2,1)),
                nn.Conv2d(12,20,(5,3),padding=(2,1)),nn.SiLU(),nn.AvgPool2d((2,1)),
                nn.Conv2d(20,24,(3,3),padding=(1,1)),nn.SiLU(),nn.AvgPool2d((2,1)))
            dim=24*8;extra=3
        else:self.spectral=nn.Identity();dim=704 if family=='hybrid' else 128;extra=0
        self.proj=nn.Sequential(TimeNorm(dim),nn.Conv1d(dim,width,1),nn.SiLU())
        self.blocks=nn.Sequential(*(Block(width,d,dropout) for d in dilations))
        self.out=nn.Sequential(TimeNorm(width),nn.Conv1d(width,outputs,1))
        self.context_frames=extra+2*sum(dilations)
    def forward(self,x):
        x=self.spectral(x);b,c,f,t=x.shape;x=x.reshape(b,c*f,t)
        return self.out(self.blocks(self.proj(x))).transpose(1,2)

def load_model(p):
    ck=torch.load(p,map_location='cpu',weights_only=False)
    m=OnsetNet(**ck['args']);m.load_state_dict(ck['state_dict']);m.eval()
    return m,ck
