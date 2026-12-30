"""Two synchronised replays rendered from measured MuJoCo states."""
from pathlib import Path
from unittest.mock import patch
import imageio.v2 as iio
from PIL import Image, ImageDraw, ImageFont
import numpy as np
from protocol import PAIR, RUN, checkpoint_policy, torch, json
from physical_ai.env import ManipulationEnv
import mujoco as mj

folder = RUN/"videos"
folder.mkdir(exist_ok=True,parents=True)


def font(size, bold=False):
    for path in ("/System/Library/Fonts/Supplemental/Arial"+(" Bold" if bold else "")+".ttf",
                 "DejaVuSans"+("-Bold" if bold else "")+".ttf"):
        try:
            return ImageFont.truetype(path,size)
        except OSError:
            pass
    raise FileNotFoundError("Arial or DejaVu Sans")


def replay(env, name, seed):
    report=json.loads((RUN/"measure"/(name+".json")).read_text())
    row=next(x for x in report["episodes"] if x["seed"]==seed)
    path=Path(report["checkpoint"])
    if not path.exists():
        kind=name.split("_")[1]
        path=Path("artifacts/ur5e/cup_plate")/kind/("last.zip" if kind=="rl" else "best.ts")
    pi,obs,meta=checkpoint_policy(path,report["kind"],*PAIR)
    assert meta.get("evaluation_sha256",meta["sha256"])==report["checkpoint_sha256"]
    x,_=env.reset(seed=seed)
    if hasattr(pi,"reset"):
        with torch.no_grad():
            pi.reset()
    samples=[env.data.qpos.copy()]
    original=mj.mj_step

    def record(model, data, nstep):
        original(model,data,nstep=nstep)
        samples.append(data.qpos.copy())

    with patch.object(mj,"mj_step",record):
        for i in range(1000):
            action=pi(x if obs=="state" else env.bc_observation())
            x,_,d,t,info=env.step(action)
            if d or t:
                break
    assert row["success"]==info["is_success"] and row["steps"]==i+1
    return samples,row


def run(names=("old_rl","ridge_rl_base"),seed=90000,dest="compare"):
    dark="#112339"
    colors=["#FFB786","#63E6C9"]
    label,number,small=font(25,True),font(22,True),font(18)
    with ManipulationEnv(*PAIR) as env, mj.Renderer(env.model,height=480,width=624) as renderer:
        pairs=[replay(env,name,seed) for name in names]
        cam=mj.MjvCamera()
        cam.lookat[:]=[.47,.05,.535]
        cam.distance=.76
        cam.azimuth=154
        cam.elevation=-18
        data=mj.MjData(env.model)
        indices=list(range(0,540,5))+list(range(540,715))+list(range(715,951,5))
        with iio.get_writer(folder/(dest+".mp4"),fps=20,codec="libx264",quality=8) as writer:
            for index in indices:
                sheet=Image.new("RGB",(1280,640),dark)
                draw=ImageDraw.Draw(sheet)
                for k, (frames,row) in enumerate(pairs):
                    data.qpos[:]=frames[min(2*index,len(frames)-1)]
                    mj.mj_forward(env.model,data)
                    renderer.update_scene(data,camera=cam)
                    x=12+632*k
                    sheet.paste(Image.fromarray(renderer.render()),(x,64))
                    title=["До  /  Бросок","После  /  Установка на опору"][k]
                    draw.text((x+10,18),title,font=label,fill=colors[k])
                    z=float(data.body("cup0").xpos[2])
                    draw.text((x+612,21),f"Z   {z*100:.1f} см",font=small,fill="white",anchor="ra")
                    draw.text((x+10,561),f"Скорость при касании по Z    {row['contact_vz_abs']:.3f} м/с",
                              font=number,fill=colors[k])
                    delay=row["contact_to_release_ms"]
                    draw.text((x+10,600),f"Пальцы отпустили за {-delay} мс до опоры" if delay<0
                              else f"Пальцы отпустили через {delay} мс после касания",
                              font=small,fill="white")
                draw.rounded_rectangle((519,82,761,117),radius=15,fill=dark)
                speed="× 0,2" if 540<=index<715 else "× 1"
                draw.text((640,100),f"{index/100:.2f} с      |      {speed}",anchor="mm",font=small,fill="white")
                if index in (600,660,685):
                    sheet.save(folder/f"{dest}_{index}.png")
                writer.append_data(np.array(sheet))


if __name__=="__main__":
    run()
