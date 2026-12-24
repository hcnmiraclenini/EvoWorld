"""One history-conditioned policy. Output per day and channel: hold, up, down."""
import torch
from torch import nn
from torch.nn import functional as F

def pool24(x):
    return x.unflatten(-1,(-1,24)).mean(-1)

def cues(x,y):
    # y consists of predicted 24-hour levels only. No observed future or calendar fields.
    m=x.mean(-1,True)
    s=(x.var(-1,keepdim=True)+.0196).sqrt()
    z=(x-m)/s
    day=z.unflatten(-1,(4,24))
    mean=day.mean(-1)
    wave=day-mean.unsqueeze(-1)
    repeat=wave.mean(-2).square().mean(-1,True)
    rate=z.diff(dim=-1).abs().mean(-1,True)
    active=x.diff(dim=-1).abs().mean(-1,True)
    flat=(x.diff(dim=-1).abs()<1e-6).float().mean(-1,True)
    trend=mean.diff(dim=-1)
    change=mean.std(-1,keepdim=True)
    same=trend[...,-2:-1]*trend[...,-1:]
    last=mean[...,-1:]
    dev=(y-m)/s
    shift=m.mean(1,True).expand_as(m)
    local=last.mean(1,True).expand_as(m)
    group=((m*shift).tanh()+1)*.5
    # Positive and negative evidence always enter through the same scoring function.
    signed=torch.cat([mean,m,m/s,shift,last,local,trend,z[...,-4:].mean(-1,True),z[...,-12:].mean(-1,True)],-1).clamp(-3,3)
    other=torch.cat([s.log(),change,repeat,rate,active,flat,(m/s).abs().log1p(),same,group,
                     (last-local).abs(),mean.max(-1,True).values-mean.min(-1,True).values,
                     (wave[...,-1,:]-wave[...,-2,:]).square().mean(-1,True)],-1).clamp(-3,3)
    return signed,other,dev.clamp(-3,3),s

class LevelPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.ctx=nn.Sequential(nn.Linear(26,48),nn.SiLU(),nn.Linear(48,32),nn.SiLU())
        self.predict=nn.Sequential(nn.Linear(36,32),nn.SiLU(),nn.Linear(32,3))
    def forward(self,u,v,d):
        t=torch.arange(1,d.size(-1)+1,device=d.device,dtype=d.dtype)
        day=torch.stack([t/30,torch.log1p(t)/3.5,torch.exp(-t/6)],-1).expand(*d.shape,3)
        def read(sign):
            h=self.ctx(torch.cat([u*sign,v],-1)).unsqueeze(-2).expand(*d.shape,32)
            return self.predict(torch.cat([h,day,d.unsqueeze(-1)*sign],-1))
        a,b=read(1),read(-1)
        logits=torch.stack([(a[...,0]+b[...,0])*.5,a[...,1],b[...,1]],-1)
        prob=logits.softmax(-1)
        amp=torch.stack([a[...,2],b[...,2]],-1).sigmoid()*1.45
        return prob,amp,logits

def propose(x,y,net):
    u,v,d,s=cues(x,y)
    prob,amp,_=net(u,v,d)
    mag=(amp*prob[...,1:])
    signed=(mag[...,0]-mag[...,1])
    return signed*s,prob,s



def evidence(x,pred,net):
    m=x.mean(-1,True)
    sd=(x.var(-1,keepdim=True)+.02).sqrt()
    day=pool24(x)
    change=x.diff(dim=-1).abs().mean(-1,True)
    flat=(x.diff(dim=-1).abs()<1.e-5).float().mean(-1,True)
    live=(1-flat)*change.square()/(change.square()+.14**2)
    calm=(1+(day.std(-1,keepdim=True)/(.1+sd)).square()).reciprocal()
    y=pool24(pred)
    _,prob,_=propose(x,y,net)
    sign=prob[...,1]-prob[...,2]
    confidence=(4*(sign.abs()-.035).clamp(0,.7)*(1-prob[...,0])).clamp(0,1)
    extreme=((m.abs()-1.2)/.65).clamp(0,1)
    joint=((m.sign()*m.sign().mean(1,True))*2).clamp(0,1)
    shock=1-(extreme.mean(1,True)*3.5).clamp(0,1)*joint
    safe=1/(1+((m.abs()/(sd+.12))/2.3)**4)
    wave=x.unflatten(-1,(4,24))-day.unsqueeze(-1)
    repeat=wave.mean(-2).square().mean(-1,True)/(.014+wave.square().mean((-1,-2))[...,None])
    # Common level can shift. Preserve it while shrinking deviations shared by oscillatory channels.
    common=(m*live).sum(1,True)/(.01+live.sum(1,True))
    speed=change**4/(change**4+.275**4)
    return y,m,sd,live,calm,sign,confidence,shock,safe,repeat,common,speed

def change_level(values,c):
    y,m,sd,live,calm,sign,gain,shock,safe,repeat,common,speed=values
    # Smoothly switch mechanisms using cross-channel dispersion inside the observed history.
    vol=sd.square().mean(1,True).sqrt()
    route=(1+(c['cut']/vol)**20).reciprocal()
    target=c['center']*common
    pull=(target-y).clamp(-1.6,1.6)
    prior=-y.clamp(-1.6,1.6)
    backed=(sign*prior>0).float()*gain
    strong=prior*live*calm*(.30+.70*backed)
    # Correct a predicted level only in a regime that offers forward support.
    gate=shock
    focus=live*repeat
    # The selected rule combines equilibrium pull with a bounded extension of the predicted shift.
    short=focus*gate*(.25+.75*calm)*(pull*c['pull']+c['memory']*(m-y).clamp(-.4,.4))
    z=strong*route+short*(1-route)
    return z.sign()*(z.abs()-.012).clamp(0,.5)

def correct(x,pred,net,c):
    value=change_level(evidence(x,pred,net),c)
    u=torch.arange(1,value.size(-1)+1,device=x.device,dtype=x.dtype)
    v=value*(1-torch.exp(-u/4))*c['weight']
    return pred+v.repeat_interleave(24,-1)

