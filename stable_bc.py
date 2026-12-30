"""BC with an internal positional encoding, compact visual features and optional joints."""
import argparse
import time
import random
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from physical_ai.bc import save_bc
from physical_ai.data import EpisodeDataset,check_disjoint,episode_key
from protocol import DATA,RUN,TARGET,write

class VisualBC(nn.Module):
    def __init__(self,proprio,mean,std):
        super().__init__()
        self.use_proprio=proprio
        self.proprio_dim=16
        self.register_buffer("mu",mean)
        self.register_buffer("sd",std)
        self.register_buffer("clock",torch.zeros((),dtype=torch.long))
        self.register_buffer("centres",torch.arange(0.,260.,2.))
        self.head=nn.Sequential(nn.Linear(130+3*14*14+(16 if proprio else 0),128),nn.SiLU(),
                                nn.Linear(128,96),nn.SiLU(),nn.Linear(96,4),nn.Tanh())

    @torch.jit.export
    def reset(self):
        self.clock.zero_()

    def estimate(self,image,prop,t):
        temporal=torch.exp(-.5*((t.float().view(-1,1)-self.centres)/2.0)**2)
        # Normalise each colour plane spatially. Blur and compression still matter.
        planes=image.reshape(-1,3,196)
        contrast=planes-planes.mean(2,keepdim=True)
        norm=contrast/planes.std(2,keepdim=True,unbiased=False).clamp(min=.05)
        parts=[temporal*4,norm.flatten(1)*.008]
        if self.use_proprio:
            parts.append(.025*((prop-self.mu)/self.sd).clamp(-4,4))
        return self.head(torch.cat(parts,dim=1))

    def forward(self,rgb,proprio):
        image=F.avg_pool2d(rgb,6).flatten(1)
        result=self.estimate(image,proprio,self.clock.expand(rgb.shape[0]))
        self.clock.add_(1)
        return result

def cache(ds):
    features=ds.root/"pooled.pt"
    # Cache outside the official data directory.
    features=RUN/TARGET/"cache"/(ds.root.name+".pt")
    if features.exists():
        saved=torch.load(features,weights_only=True)
        assert saved["metadata"]==ds.metadata
        return saved["tensors"]
    frames=[]
    for ep,(a,b) in enumerate(zip(ds.offsets,ds.offsets[1:])):
        rgb,prop,cmd=[torch.stack(items) for items in zip(*(ds[i] for i in range(a,b)))]
        frames.append((F.avg_pool2d(rgb,6).flatten(1),prop,torch.arange(b-a),cmd))
    tensors=tuple(torch.cat(xs) for xs in zip(*frames))
    features.parent.mkdir(parents=True,exist_ok=True)
    torch.save(dict(metadata=ds.metadata,tensors=tensors),features)
    return tensors

def train(name):
    start=time.monotonic()
    seed=0
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    prefix="augmented_" if name=="robust" else ""
    a,b=[EpisodeDataset(DATA/(prefix+split)) for split in ("train","val")]
    check_disjoint(a,b)
    count=25 if name=="quarter" else 100
    assert (len(a.metadata),len(b.metadata))==(100,20)
    x,p,t,y=[z[:a.offsets[count]] for z in cache(a)]
    vx,vp,vt,vy=cache(b)
    print(name,len(t),len(vt),flush=True)
    out=RUN/"v2"/name
    out.mkdir(parents=True,exist_ok=True)
    if (out/"history.json").exists():
        raise FileExistsError(out)
    net=VisualBC(name!="baseline",p.mean(0),p.std(0,unbiased=False).clamp(min=.01))
    config=dict(robot="ur5e",task="cup_plate",data_format="lerobot_v3",use_proprio=net.use_proprio,
                seed=seed,architecture="VisualBC",batch_size=128,lr=.002,epochs=30,
                train_episode_keys=[__import__('json').loads(episode_key(m)) for m in a.metadata[:count]],
                val_episode_keys=[__import__('json').loads(episode_key(m)) for m in b.metadata])
    write(out/"config.json",config)
    opt=torch.optim.AdamW(net.parameters(),lr=config["lr"])
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,30,eta_min=.0001)
    rng=torch.Generator().manual_seed(seed)
    history=[]
    best=float("inf")
    for epoch in range(1,31):
        net.train()
        total=0.
        for ids in torch.randperm(len(t),generator=rng).split(config["batch_size"]):
            opt.zero_grad(set_to_none=True)
            loss=F.mse_loss(net.estimate(x[ids],p[ids],t[ids]),y[ids])
            loss.backward()
            opt.step()
            total+=float(loss.detach())*len(ids)
        sched.step()
        net.eval()
        with torch.no_grad():
            mse=float(F.mse_loss(net.estimate(vx,vp,vt),vy))
        meta=dict(config,epoch=epoch)
        history.append(dict(epoch=epoch,train_mse=total/len(y),val_mse=mse,elapsed_s=time.monotonic()-start))
        if mse<best:
            best=mse
            save_bc(out/"best.pt",net,meta)
        if epoch==30:
            save_bc(out/"last.pt",net,meta)
        write(out/"history.json",history)
    print(name,"best",best,flush=True)
if __name__=="__main__":
    import sys
    for name in sys.argv[1:]:
        assert name in ["baseline","quarter","proprio","robust"]
        train(name)
