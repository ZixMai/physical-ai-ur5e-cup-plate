from pathlib import Path
import numpy as np
import sys
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.common.logger import configure
from physical_ai.env import ManipulationEnv, DISCOUNT
from physical_ai.mixture import DualPolicy, ManipulationFeatures
from physical_ai.rl import load_rl,sha256
from protocol import PAIR,write

class Approach(ManipulationEnv):
    def quality(self,x):
        p=x[22:25]
        ee=x[16:19]
        t=x[19:22]
        r=np.linalg.norm(t[:2]-p[:2])
        dz=abs(t[2]-p[2]-.012)
        opening=min(x[6:8])
        return (3*np.exp(-r/.05)+2*np.exp(-dz/.085)+2*opening/.045+
                4*np.exp(-r/.012-dz/.04)+2*np.exp(-np.linalg.norm(ee-p)/.06))
    def reset(self,**kwargs):
        x,info=super().reset(**kwargs)
        self.q=self.quality(x)
        return x,info
    def step(self,a):
        x,r,done,cut,info=super().step(a)
        q=self.quality(x)
        # Temporary shaping for pretraining only, never used in evaluation
        if self.steps<=30:
            r=.08*r+2*(q-self.q)+.04*q
        self.q=q
        if self.steps>30 and x[24]<.445 and x[23]<-.1:
            done=True
        return x,r,done,cut,info

def test(model):
    with ManipulationEnv(*PAIR,max_steps=230) as env:
        hits,lift=0,0
        for seed in range(50000,50005):
            x,_=env.reset(seed=seed)
            peak=0
            for i in range(230):
                a,_=model.predict(x,deterministic=True)
                x,_,d,t,info=env.step(a)
                peak=max(peak,x[24])
                if d or t: break
            hits+=int(info["is_success"])
            lift+=int(peak>.5)
    return hits,lift

def train(name,seed):
    torch.set_num_threads(1)
    source=Path("runs/ppo/stage_010/last.zip")
    base,_=load_rl(source,*PAIR)
    out=Path("runs",name)
    out.mkdir(parents=True,exist_ok=True)
    env=SubprocVecEnv([lambda:Monitor(Approach(*PAIR,max_steps=180))]*6,start_method="spawn")
    settings=dict(seed=seed,n_steps=256,batch_size=256,n_epochs=8,learning_rate=.00065,
                  gamma=DISCOUNT,ent_coef=.0001,device="cpu")
    model=PPO(DualPolicy,env,**settings,policy_kwargs=dict(
        net_arch=dict(pi=[],vf=[128,128]),log_std_init=-2.3,
        features_extractor_class=ManipulationFeatures,features_extractor_kwargs={"proprio_dim":16}))
    carry=model.policy.action_net.carry
    carry[:4].load_state_dict(base.policy.mlp_extractor.policy_net.state_dict())
    carry[4].load_state_dict(base.policy.action_net[0].state_dict())
    assert all(not x.requires_grad for x in carry.parameters())
    initial=torch.nn.utils.parameters_to_vector(model.policy.parameters()).detach().clone()
    model.set_logger(configure(str(out),["csv"]))
    best=-1
    def save(stem,phase):
        path=out/(stem+".zip")
        model.save(path)
        delta=float((torch.nn.utils.parameters_to_vector(model.policy.parameters()).detach()-initial).norm())
        write(path.with_suffix(".json"),dict(schema=1,algorithm="PPO",robot=PAIR[0],task=PAIR[1],
              timesteps=model.num_timesteps,parameter_delta_l2=delta,seed=seed,reward_stage=phase,
              sha256=sha256(path),config=dict(**settings,transfer=str(source),transfer_sha256=sha256(source),
              n_envs=6,architecture="DualPolicy",auxiliary="Approach",fine_tune_lr=.00008)))
    try:
        for i in range(24):
            model.learn(15360,reset_num_timesteps=False)
            hits,lift=test(model)
            print(i,model.num_timesteps,hits,lift,flush=True)
            if hits*10+lift>best:
                best=hits*10+lift
                save("warm","reach")
            if hits==5: break
        if best<10: return
        env.close()
        env=SubprocVecEnv([lambda:Monitor(ManipulationEnv(*PAIR,max_steps=200))]*6,start_method="spawn")
        model=PPO.load(out/"warm.zip",env=env,learning_rate=.00008,device="cpu")
        model.set_logger(configure(str(out/"place"),["csv"]))
        best=-1
        for i in range(16):
            model.learn(12288,reset_num_timesteps=False)
            hits,lift=test(model)
            print("place",i,model.num_timesteps,hits,lift,flush=True)
            if hits>best:
                best=hits
                save("last","place")
            if hits==5: break
    finally:
        env.close()
if __name__=="__main__":
    train(sys.argv[1],int(sys.argv[2]))
