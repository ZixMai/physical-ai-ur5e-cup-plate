"""Continue PPO from the validated grasp policy. No demonstration labels."""
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import SubprocVecEnv
from physical_ai.gentle import GentlePolicy
from physical_ai.mixture import ManipulationFeatures
from physical_ai.env import ManipulationEnv, DISCOUNT
from physical_ai.rl import load_rl
from protocol import PAIR, RUN, write, sha256, torch
import sys

source = RUN/"dual/last.zip"
out = RUN/"gentle"
settings = dict(seed=37, n_steps=192, batch_size=192, n_epochs=6,
                learning_rate=.00018, gamma=DISCOUNT, device="cpu")


class SoftReward(ManipulationEnv):
    def step(self, action):
        vz = self.data.qvel[-4]
        x, reward, done, cut, info = super().step(action)
        xy = np.linalg.norm(x[22:24]-x[29:31])
        height = x[24]-x[31]
        if xy < .08:
            reward += .06*np.exp(-xy/.02)
            if height < .018:
                reward -= .9 * max(0., -vz-.05)
                reward += .15*np.exp(-abs(height)/.005-xy/.012)
            if x[6:8].mean() > .030 and height > .002:
                reward -= min(1., height*40)
        return x, float(reward), done, cut, info


def make():
    return SoftReward(*PAIR, max_steps=195)


def test(model, verbose=False):
    with ManipulationEnv(*PAIR,max_steps=230) as env:
        for seed in range(50000,50001 if verbose else 50006):
            x,_=env.reset(seed=seed)
            impact=0.
            for i in range(230):
                a=model.predict(x,deterministic=True)[0]
                if verbose and i>=58 and (i%5==0 or x[23]>.14):
                    print(i,*np.rint(np.r_[x[16:25],x[6:8],a]*1000).astype(int),
                          env.data.ncon,round(env.data.qvel[-4],3))
                if x[23]>.13 and x[24]<.47:
                    impact=max(impact,-env.data.qvel[-4])
                x,_,d,t,info=env.step(a)
                if d or t: break
            print(seed,info["is_success"],i+1, x[22:25],round(impact,3))


def train(debug=False):
    base,_=load_rl(source,*PAIR)
    env=make() if debug else SubprocVecEnv([make]*6,start_method="spawn")
    model=PPO(GentlePolicy,env,**settings,policy_kwargs=dict(
        net_arch=dict(pi=[],vf=[128,128]),log_std_init=-3.9,
        features_extractor_class=ManipulationFeatures,features_extractor_kwargs={"proprio_dim":16}))
    actor=model.policy.action_net
    actor.pick.load_state_dict(base.policy.action_net.state_dict())
    initial=torch.nn.utils.parameters_to_vector(actor.head.parameters()).detach().clone()
    try:
        if debug:
            test(model,True)
            return
        model.set_logger(configure(str(out),["csv"]))
        for i in range(4):
            model.learn(11520,reset_num_timesteps=False)
            path=out/f"step_{model.num_timesteps}.zip"
            model.save(path)
            delta=float((torch.nn.utils.parameters_to_vector(actor.head.parameters()).detach()-initial).norm())
            write(path.with_suffix(".json"),dict(schema=1,algorithm="PPO",robot=PAIR[0],task=PAIR[1],
                  timesteps=model.num_timesteps,parameter_delta_l2=delta,seed=settings["seed"],
                  sha256=sha256(path),config=dict(**settings,transfer=str(source),transfer_sha256=sha256(source),
                  n_envs=6,architecture="GentlePolicy",auxiliary="SoftReward")))
            print(path,delta)
            test(model)
    finally:
        env.close()


if __name__=="__main__":
    train("debug" in sys.argv)
