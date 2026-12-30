"""Two PPO actor heads. The gate uses geometry, neither head contains action labels."""
import torch
from torch import nn
from stable_baselines3.common.policies import ActorCriticPolicy
from physical_ai.curriculum import ManipulationFeatures

class Experts(nn.Module):
    def __init__(self):
        super().__init__()
        self.carry=nn.Sequential(nn.Linear(41,128),nn.Tanh(),nn.Linear(128,128),
                                 nn.Tanh(),nn.Linear(128,4),nn.Tanh())
        self.approach=nn.Sequential(nn.Linear(7,64),nn.Tanh(),nn.Linear(64,64),
                                    nn.Tanh(),nn.Linear(64,4),nn.Tanh())
        self.approach[-2].weight.data.mul_(0.05)
        self.approach[-2].bias.data.zero_()
        self.carry.requires_grad_(False)
    def forward(self,x):
        obj=x[:,22:25]
        target=x[:,19:22]
        ee=x[:,16:19]
        # Smooth spatial partition around a reachable grasp. No history or counter.
        d=(ee-obj)
        near=torch.linalg.vector_norm(d[:,:2],dim=1,keepdim=True)
        s=torch.maximum((d[:,2:]-0.040)*600,(near-0.017)*800)
        s=torch.minimum(s,(0.448-obj[:,2:])*500)
        s=torch.minimum(s,(-0.085-obj[:,1:2])*500)
        w=torch.sigmoid(s)
        feature=torch.cat((35*(target-obj),20*d,x[:,6:7]),dim=1)
        return w*self.approach(feature)+(1-w)*self.carry(x)

class DualPolicy(ActorCriticPolicy):
    def _build(self,lr_schedule):
        super()._build(lr_schedule)
        self.action_net=Experts()
        self.optimizer=self.optimizer_class([p for p in self.parameters() if p.requires_grad],
                                             lr=lr_schedule(1),**self.optimizer_kwargs)
