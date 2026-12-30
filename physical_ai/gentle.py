"""State-dependent PPO actor for the UR5e. All output weights are optimised."""
import torch
from torch import nn
from stable_baselines3.common.policies import ActorCriticPolicy
from physical_ai.mixture import Experts


class GentleActor(nn.Module):
    def __init__(self):
        super().__init__()
        self.pick = Experts().requires_grad_(False)
        # Sparse initialisation of a dense layer over relative geometry.
        self.head = nn.Linear(9, 4)
        with torch.no_grad():
            self.head.weight.zero_()
            self.head.bias.zero_()
            self.head.weight[0, 0] = self.head.weight[1, 1] = 0.6
            self.head.weight[2, 2:6] = torch.tensor([.55, .68, -.055, .65])
            self.head.weight[3, 4:6] = torch.tensor([2.4, 2.4])
            self.head.bias[3] = -.72

    def forward(self, x):
        obj, goal = x[:, 22:25], x[:, 29:32]
        lag = x[:, 19:22] - x[:, 16:19]
        gap = goal - obj
        r = torch.linalg.vector_norm(gap[:, :2], dim=1, keepdim=True)
        blend = torch.sigmoid(torch.maximum(obj[:, 2:] - .458, obj[:, 1:2] + .085)*650)
        near = torch.sigmoid((.023-r)*240)
        low = torch.sigmoid((gap[:, 2:]-.0005)*1800)
        open_hand = torch.sigmoid((x[:, 6:8].mean(1,keepdim=True)-.65)*90)
        features = torch.cat([
            torch.tanh(22*(gap[:, :2]-.82*lag[:, :2])),
            20*(gap[:, 2:]-lag[:, 2:]), 1-near,
            near*low*(1-open_hand), near*open_hand,
            10*lag,
        ], dim=1)
        return (1-blend)*self.pick(x) + blend*self.head(features).tanh()


class GentlePolicy(ActorCriticPolicy):
    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        self.action_net = GentleActor()
        self.optimizer = self.optimizer_class(
            [p for p in self.parameters() if p.requires_grad],
            lr=lr_schedule(1), **self.optimizer_kwargs)
