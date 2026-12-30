"""Диагностика фазы провала на состояниях curriculum. Не итоговая оценка."""
from physical_ai.curriculum import CurriculumEnv
from physical_ai.rl import load_rl
import json
import sys
import torch
import numpy as np
torch.set_num_threads(1)
recipe=json.load(open("configs/ppo_calibrated.json"))
s=recipe["stages"][11]["train"]["curriculum_bank"]
with CurriculumEnv("ur5e","cup_plate",state_bank=s,phase=67,normal_fraction=0,max_steps=250) as env:
    print("phases",np.unique(env.bank["phase"]))
    for path in sys.argv[1:]:
        policy, _ = load_rl(path,"ur5e","cup_plate")
        for phase in [70,68,67,66,64,60,30,0]:
            env.phase = phase
            hits = 0
            stats = []
            for seed in range(3):
                x,_ = env.reset(seed=50000+seed)
                before = x.copy()
                z = x[24]
                for step in range(250):
                    a,_=policy.predict(x,deterministic=True)
                    x,_,done,timeout,info=env.step(a)
                    z=max(z,x[24])
                    if done or timeout:
                        break
                hits += info["is_success"]
                stats.append([z,x[24],np.linalg.norm(x[22:25]-x[-3:]),*x[16:19],x[6]])
            print(path.split("/")[-2],phase,hits,np.round(np.mean(stats,0),3))
