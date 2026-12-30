"""Дополнительные прогоны PPO от сохранённой стадии, без подстановки действий."""
from pathlib import Path
import json
import sys
import torch
from physical_ai.rl import train
from physical_ai.curriculum import CurriculumEnv
from physical_ai.evaluate import checkpoint_policy
from protocol import PAIR

def verify(file,phase,bank):
    policy,_,_ = checkpoint_policy(file, "rl", *PAIR)
    with CurriculumEnv(*PAIR, state_bank=bank, phase=phase, normal_fraction=0, max_steps=300) as env:
        hits = 0
        for seed in range(50000,50005):
            state,_=env.reset(seed=seed)
            for _ in range(300):
                state,_,done,stop,info=env.step(policy(state))
                if done or stop:
                    break
            hits += int(info["is_success"])
    return hits

def bridge(parent, run, start, end, rate, window, scale, sampling):
    source = Path(parent)
    recipe = json.loads(Path("configs/ppo_calibrated.json").read_text())
    kw = dict(recipe["stages"][12]["train"])
    kw.update(seed=sampling, learning_rate=rate, max_steps=220, total_steps=61440)
    for idx,phase in enumerate(range(start,end-1,-1)):
        dest = Path("runs",run,f"p{phase}")
        kw.update(curriculum_phase=phase, curriculum_window=window)
        field = "transfer" if not idx else "resume"
        if not (dest/"last.zip").exists():
            train(*PAIR,dest,**kw,**{field:str(source)},exploration_scale=scale if idx==0 else 1.0)
        source = dest/"last.zip"
        hits = verify(source,phase,kw["curriculum_bank"])
        print("Проверка фазы",phase,hits,"из 5",flush=True)
        if hits < 3:
            break

if __name__=="__main__":
    torch.set_num_threads(1)
    parent,run,start,end,lr,w,scale,seed=sys.argv[1:]
    bridge(parent,run,int(start),int(end),float(lr),int(w),float(scale),int(seed))
