"""Evaluate without changing actions, timing, dynamics, rewards or success."""
from unittest.mock import patch
import numpy as np
from physical_ai import env as sim
from physical_ai import evaluate as ev
from protocol import PAIR, RUN, CONFIG, write, torch, json, sys, Path

step_native = sim.mujoco.mj_step


class Meter(sim.ManipulationEnv):
    def reset(self, **kw):
        result = super().reset(**kw)
        self.armed = False
        self.touch = self.release = self.speed = self.height = self.rim = None
        self.lost = 0
        self.body = self.model.geom_bodyid
        self.cup = self.model.body("cup0").id
        self.plate = self.model.geom("plate0").id
        self.target = self.model.body("target0").id
        self.fingers = {self.model.body(side+"_finger").id for side in ("left","right")}
        self.z = self.model.joint("cup0_free").qposadr[0]+2
        self.v = self.model.joint("cup0_free").dofadr[0]+2
        return result

    def observe(self, model, data, nstep):
        # Split identical integrator steps only during the approach to contact.
        for _ in range(nstep):
            z, vz, time = data.qpos[self.z], data.qvel[self.v], data.time
            step_native(model, data)
            # mj_step leaves contacts computed at the beginning of this millisecond.
            held = False
            for g1,g2 in data.contact.geom:
                if self.body[g1] == self.cup:
                    other = g2
                elif self.body[g2] == self.cup:
                    other = g1
                else:
                    continue
                if self.body[other] in self.fingers:
                    held = True
                if self.body[other] == self.target and self.touch is None:
                    self.touch, self.speed = float(time), float(abs(vz))
                    self.rim = bool(other != self.plate)
            if self.release is None:
                if not held and self.lost == 0:
                    self.start = (float(time), float(1000*(z-self.goals[0,2])))
                self.lost = 0 if held else self.lost+1
                if self.lost >= 10:
                    self.release, self.height = self.start

    def step(self, action):
        if self.armed and (self.touch is None or self.release is None):
            with patch.object(sim.mujoco, "mj_step", self.observe):
                result = super().step(action)
        else:
            result = super().step(action)
        state, _, done, cut, info = result
        self.armed |= bool(state[24] > .465)
        if done or cut:
            delay = None if self.touch is None or self.release is None else round((self.release-self.touch)*1000)
            self.log.append(dict(release_mm=self.height, contact_vz_abs=self.speed,
                                 contact_to_release_ms=delay, rim=self.rim,
                                 xy_mm=float(np.linalg.norm(state[22:24]-state[29:31])*1000),
                                 gentle=bool(info["is_success"] and delay is not None and delay>=0
                                             and self.speed<.1 and not self.rim)))
        return result


def measure(path, name, seed=90000, n=50, variant="base", limit=1000):
    kind = "rl" if path.suffix==".zip" else "bc"
    pi, obs, meta = ev.checkpoint_policy(path,kind,*PAIR)
    params = {} if variant=="base" else json.loads((CONFIG/f"holdout_{variant}.json").read_text())
    Meter.log = []
    with patch.object(ev,"ManipulationEnv",Meter):
        result = ev.evaluate(*PAIR,pi,obs,range(seed,seed+n),params,max_steps=limit)
    result.update(checkpoint=str(path), kind=kind, checkpoint_sha256=meta["sha256"])
    for row, diag in zip(result["episodes"], Meter.log, strict=True):
        row.update(diag)
    result["gentle_count"]=sum(row["gentle"] for row in Meter.log)
    for k in ("release_mm","contact_vz_abs","contact_to_release_ms","xy_mm"):
        values=[row[k] for row in Meter.log if row[k] is not None]
        if values:
            result[k]=dict(n=len(values),median=float(np.median(values)),min=min(values),max=max(values))
    ev.save_result(result,RUN/"measure"/(name+".json"))
    print(name,result["successes"],result["gentle_count"],result.get("contact_vz_abs"),
          result.get("contact_to_release_ms"),result.get("release_mm"),flush=True)


if __name__=="__main__":
    for job in sys.argv[1:]:
        file,name,start,n,variant=job.split(":")
        measure(Path(file),name,int(start),int(n),variant)
