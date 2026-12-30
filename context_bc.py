"""Fit a separate regularised linear map per time step from demonstration frames."""
import numpy as np
from torch import nn
from torch.nn import functional as F
from ridge_bc import (DATA, RUN, torch, sha256, check_disjoint, cache, EpisodeDataset,
                      episode_key, json, time, write, save_bc)
import sys


def patch_rgb(rgb: torch.Tensor):
    # Fixed overview camera. Suppress neutral background and normalise illumination.
    patch = rgb[:, :, 43:54, 39:51]
    red = (patch[:,0]-1.12*patch[:,1]).clamp(min=0).flatten(1)
    return F.normalize(red,dim=1)


class ContextBC(nn.Module):
    def __init__(self, mean, axes, mu, sigma, use_proprio, gain, length):
        super().__init__()
        self.proprio_dim = 16
        self.use_proprio = use_proprio
        self.gain = gain
        self.register_buffer("center",mean)
        self.register_buffer("axes",axes)
        self.register_buffer("mu",mu)
        self.register_buffer("sigma",sigma)
        self.register_buffer("first",torch.zeros(1,axes.shape[1]))
        self.register_buffer("time",torch.zeros((),dtype=torch.long))
        self.register_buffer("weights",torch.zeros(length,1+axes.shape[1]+(16 if use_proprio else 0),4))

    @torch.jit.export
    def reset(self):
        self.time.zero_()
        self.first.zero_()

    def project(self,rgb):
        return ((patch_rgb(rgb)-self.center)@self.axes).clamp(-3,3)

    def inputs(self,start,prop):
        parts=[torch.ones_like(start[:,:1]),start]
        if self.use_proprio:
            parts.append(self.gain*((prop-self.mu)/self.sigma).clamp(-4,4))
        return torch.cat(parts,dim=1)

    def forward(self,rgb,proprio):
        if int(self.time)==0 or self.first.size(0)!=rgb.size(0):
            self.first=self.project(rgb)
        step=int(self.time)
        self.time.add_(1)
        if step>=self.weights.size(0):
            return rgb.new_zeros((rgb.size(0),4))
        return (self.inputs(self.first,proprio)@self.weights[step]).clamp(-1,1)


def initial(ds):
    with np.load(RUN/"first"/(ds.root.name+".npz"),allow_pickle=False) as d:
        assert d["source"].item()==sha256(ds.root/"meta/provenance.jsonl")
        return torch.from_numpy(d["rgb"]).permute(0,3,1,2).float()/255


@torch.no_grad()
def fit(name,k=2,gain=.08,alpha=.25,root="context"):
    start=time.monotonic()
    torch.manual_seed(0)
    prefix="augmented_" if name=="robust" else ""
    a,b=[EpisodeDataset(DATA/(prefix+split)) for split in ("train","val")]
    check_disjoint(a,b)
    count=25 if name=="quarter" else 100
    _,p,t,y=[z[:a.offsets[count]] for z in cache(a)]
    _,vp,vt,vy=cache(b)
    rgb=initial(a)[:count]
    patch=patch_rgb(rgb)
    mean=patch.mean(0)
    centered=patch-mean
    _,s,Vh=torch.linalg.svd(centered,full_matrices=False)
    axes=Vh[:k].T*(count**.5/s[:k].clamp(min=.01))
    length=int(t.max())+1
    net=ContextBC(mean,axes,p.mean(0),p.std(0,unbiased=False).clamp(min=.01),
                  name!="baseline",gain,length).eval()
    def design(frames,prop,clock):
        episode=(clock==0).long().cumsum(0)-1
        return net.inputs(net.project(frames)[episode],prop)
    X=design(rgb,p,t).double()
    Y=y.double()
    I=torch.eye(X.shape[1],dtype=X.dtype)*alpha
    I[0,0]=1e-6
    for step in range(length):
        x=X[t==step]
        target=Y[t==step]
        net.weights[step].copy_(torch.linalg.solve(x.T@x+I,x.T@target).float())
    def error(features,clock,labels):
        w=F.pad(net.weights,(0,0,0,0,0,1))
        pred=torch.bmm(features.float().unsqueeze(1),w[clock.long().clamp(max=length)]).squeeze(1)
        return float(F.mse_loss(pred.clamp(-1,1),labels))
    train=error(X,t,y)
    val=error(design(initial(b),vp,vt),vt,vy)
    config=dict(robot="ur5e",task="cup_plate",data_format="lerobot_v3",use_proprio=net.use_proprio,
                seed=0,architecture="ContextBC",alpha=alpha,gain=gain,rank=k,
                train_episode_keys=[json.loads(episode_key(m)) for m in a.metadata[:count]],
                val_episode_keys=[json.loads(episode_key(m)) for m in b.metadata])
    out=RUN/root/name
    write(out/"config.json",config)
    save_bc(out/"best.pt",net,dict(config,epoch=1))
    write(out/"history.json",[dict(epoch=1,train_mse=train,val_mse=val,elapsed_s=time.monotonic()-start)])
    print(name,train,val,flush=True)


if __name__=="__main__":
    from contact_eval import measure
    for name in sys.argv[1:]:
        fit(name)
        measure(RUN/"context"/name/"best.ts","pilot_context_"+name,50000,8,limit=195)
