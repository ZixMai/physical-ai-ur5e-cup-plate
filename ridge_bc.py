"""Candidate 3. Regularised linear BC on a causal time basis and sensor features."""
import time
import json
import torch
from torch import nn
from torch.nn import functional as F
from physical_ai.bc import save_bc
from physical_ai.data import EpisodeDataset,check_disjoint,episode_key
from protocol import *
from stable_bc import cache

class RidgeBC(nn.Module):
    def __init__(self,proprio,mean,std,rgb_gain,prop_gain):
        super().__init__()
        self.proprio_dim=16
        self.rgb_gain=rgb_gain
        self.prop_gain=prop_gain
        self.use_proprio=proprio
        self.register_buffer("mu",mean)
        self.register_buffer("sd",std)
        self.register_buffer("clock",torch.zeros((),dtype=torch.long))
        self.register_buffer("centres",torch.arange(260.))
        self.head=nn.Linear(260+3*196+(16 if proprio else 0),4,bias=False)

    @torch.jit.export
    def reset(self):
        self.clock.zero_()

    def design(self,image,prop,t):
        temporal=torch.exp(-.5*((t.float().view(-1,1)-self.centres)/.85)**2)
        planes=image.reshape(-1,3,196)
        contrast=planes-planes.mean(2,keepdim=True)
        norm=contrast/planes.std(2,keepdim=True,unbiased=False).clamp(min=.05)
        parts=[temporal,norm.flatten(1)*self.rgb_gain]
        if self.use_proprio:
            parts.append(self.prop_gain*((prop-self.mu)/self.sd).clamp(-4,4))
        return torch.cat(parts,dim=1)

    def forward(self,rgb,proprio):
        image=F.avg_pool2d(rgb,6).flatten(1)
        result=self.head(self.design(image,proprio,self.clock.expand(rgb.shape[0])))
        self.clock.add_(1)
        return result.clamp(-1,1)

@torch.no_grad()
def fit(name,rgb_gain=.006,prop_gain=.025,root="ridge"):
    t0=time.monotonic()
    torch.manual_seed(0)
    prefix="augmented_" if name=="robust" else ""
    a,b=[EpisodeDataset(DATA/(prefix+split)) for split in ("train","val")]
    check_disjoint(a,b)
    count=25 if name=="quarter" else 100
    x,p,t,y=[z[:a.offsets[count]] for z in cache(a)]
    vx,vp,vt,vy=cache(b)
    net=RidgeBC(name!="baseline",p.mean(0),p.std(0,unbiased=False).clamp(min=.01),rgb_gain,prop_gain).eval()
    config=dict(robot="ur5e",task="cup_plate",data_format="lerobot_v3",use_proprio=net.use_proprio,
                seed=0,architecture="RidgeBC",alpha=1.0,rgb_gain=rgb_gain,prop_gain=prop_gain,
                train_episode_keys=[json.loads(episode_key(m)) for m in a.metadata[:count]],
                val_episode_keys=[json.loads(episode_key(m)) for m in b.metadata])
    out=RUN/root/name
    write(out/"config.json",config)
    X=net.design(x,p,t).double()
    Y=y.double()
    W=torch.linalg.solve(X.T@X+torch.eye(X.shape[1],dtype=X.dtype)*config["alpha"],X.T@Y)
    net.head.weight.copy_(W.T.float())
    mse=float(F.mse_loss(net.head(net.design(vx,vp,vt)).clamp(-1,1),vy))
    save_bc(out/"best.pt",net,dict(config,epoch=1))
    write(out/"history.json",[dict(epoch=1,train_mse=float(F.mse_loss((X@W).clamp(-1,1),Y)),
                          val_mse=mse,elapsed_s=time.monotonic()-t0)])
    print(name,mse,flush=True)

def checkpoint(model):
    return expert() if model=="rl" else RUN/"ridge"/model/"best.ts"

if __name__=="__main__":
    for job in sys.argv[1:]:
        if job=="train":
            for model in ["baseline","proprio","quarter","robust"]:
                fit(model)
        elif job=="pilot":
            for model in ["robust","proprio","baseline","quarter"]:
                score(checkpoint(model),"pilot_ridge_"+model,50000,n=4)
        else:
            model,variant=job.split("/")
            params=None if variant=="base" else json.loads((CONFIG/f"holdout_{variant}.json").read_text())
            score(checkpoint(model),"ridge_"+model+"_"+variant,90000,params)
