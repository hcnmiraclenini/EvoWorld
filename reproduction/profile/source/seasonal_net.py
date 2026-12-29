from long import *
import torch
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(1)
class History:
    def __init__(self,x,a,d,h):
        self.d=d;self.w=7*d;self.h=h;self.a=a
        self.yr=torch.tensor(np.stack([annual(y,a,d,h) for y in x]))
        self.x=torch.tensor(x)-self.yr[:,:x.shape[1]]
        self.table=[]
        for period,count in [(d,7),(self.w,4)]:
            # At position j this table consumes only values <= j.
            t=self.x.clone()
            for i in range(1,count):t[:,period*i:]+=self.x[:,:-period*i]
            self.table.append(t/count)
        self.phase=[torch.arange(h)%p-p for p in [d,self.w]]
        self.hist=torch.arange(-max(720,self.w),0)
        self.lead=torch.arange(h)
    def pack(self,c,t):
        u=self.x[c[:,None],t[:,None]+self.hist]
        w=u[:,-self.w:]
        m=w.mean(1,True);s=(w.var(1,keepdim=True,correction=0)+.02).sqrt()
        x=((u-m)/s).clamp(-6,6)
        q=t[:,None]
        z=[]
        for a,b in zip(self.table,self.phase):
            z.append(((a[c[:,None],q+b]-m)/s).clamp(-6,6))
        v=((self.x[c[:,None],q+self.phase[1]]-m)/s).clamp(-6,6)
        last=x[:,-96:]
        features=torch.cat([last,x[:,-720:].reshape(len(t),60,12).mean(2),
                   x[:,-self.w:].reshape(len(t),84,-1).mean(2),
                   last.mean(1,True),last.std(1,keepdim=True),m.clamp(-5,5),s.log()],1)
        return features,z[0],z[1],v,m,s
class Season(nn.Module):
    def __init__(self,C,H):
        super().__init__()
        self.code=nn.Embedding(C,12)
        self.body=nn.Sequential(nn.Linear(256,192),nn.LayerNorm(192),nn.GELU(),nn.Dropout(.18),
                                 nn.Linear(192,160),nn.LayerNorm(160),nn.GELU(),nn.Dropout(.15))
        self.forecast=nn.Linear(160,H)
        self.skip=nn.Linear(244,H,bias=False)
        self.head=nn.Linear(160,4*(H//12))
        self.prior=nn.Parameter(torch.tensor([.4,.3,.1,.2]))
        nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)
    def forward(self,c,p):
        x,u,v,w,_,_=p
        z=self.body(torch.cat([x,self.code(c)],1))
        a,b,e,f=(self.prior+.30*self.head(z).view(len(c),-1,4).tanh()).repeat_interleave(12,1).unbind(-1)
        return a*u+b*v+e*w+f*x[:,90:96].mean(1,True)+self.forecast(z)+.28*self.skip(x)
def fitQ(job):
 n,seed=job
 ts=time.time();torch.manual_seed(seed)
 a=spec[n]['end_train'];H=max(spec[n]['horizons']);d=day[n];C=spec[n]['columns']
 data=History(series(n,a),a,d,H)
 net=Season(C,H)
 optim=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.015)
 sched=torch.optim.lr_scheduler.CosineAnnealingLR(optim,1800,eta_min=.00012)
 trace=[]
 for step in range(1800):
    t=torch.randint(max(720,d*28),a-H+1,(128,));c=torch.randint(0,C,(128,))
    assert int(t.max())+H<=a
    p=data.pack(c,t)
    y=((data.x[c[:,None],t[:,None]+data.lead]-p[-2])/p[-1]).clamp(-6,6)
    z=net(c,p);err=z-y
    loss=.5*err.abs().mean()+.25*F.smooth_l1_loss(z,y,beta=.2)+.25*err.square().mean()
    optim.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);optim.step();sched.step()
    if step%300==299:trace.append(float(loss))
 assert np.isfinite(trace).all()
 f=D/'stats'/f'{n}.q{seed}.pt'
 with f.open('xb') as h:torch.save(net.state_dict(),h)
 print(n,seed,round(time.time()-ts,1),trace,sha(f),flush=True)
def loadQ(n):
 models=[]
 for seed in [17,39]:
    model=Season(spec[n]['columns'],max(spec[n]['horizons']))
    model.load_state_dict(torch.load(D/'stats'/f'{n}.q{seed}.pt',weights_only=True,map_location='cpu'))
    models.append(model.eval())
 return models
@torch.inference_mode()
def qpred(models,history,c,t):
 out=[]
 for ix in torch.tensor(t).split(512):
    idx=torch.full_like(ix,c);ch=torch.zeros_like(ix)
    p=history.pack(ch,ix)
    z=sum(net(idx,p) for net in models)*.5
    out.append(z*p[-1]+p[-2]+history.yr[0,ix[:,None]+history.lead])
 return torch.cat(out).contiguous().numpy()
if __name__=='__main__':
 from multiprocessing import Pool
 jobs=[(n,s) for n in spec for s in [17,39]]
 with Pool(9) as pool:pool.map(fitQ,jobs,chunksize=1)
