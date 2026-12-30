"""Visual and numerical inspection of selected held-out rollouts. No model selection."""
import numpy as np
from PIL import Image,ImageDraw
import imageio.v2 as iio
from physical_ai.env import ManipulationEnv
from protocol import *

def inspect(name,prefix="final",case="failure"):
    result=json.loads((RUN/"measure"/f"{prefix}_{name}.json").read_text())
    path=Path(result["checkpoint"])
    assert sha256(path)==result["checkpoint_sha256"]
    pi,obs,_=checkpoint_policy(path,result["kind"],*PAIR)
    rows=result["episodes"]
    row=next((x for x in rows if x["success"]==(case=="success")),rows[0])
    seed=row["seed"]
    with ManipulationEnv(*PAIR,parameters=result["parameters"],max_steps=result["max_steps"]) as env:
        x,_=env.reset(seed=seed)
        if hasattr(pi,"reset"):
            with torch.no_grad(): pi.reset()
        images=[]
        trace=[]
        for t in range(result["max_steps"]):
            rgb=env.render()
            images.append(rgb)
            a=pi(x if obs=="state" else {"rgb":rgb,"proprio":env.proprio()})
            trace.append([t,*x[16:19],*x[22:25],*x[6:8],np.linalg.norm(x[22:24]-x[-3:-1]),*a])
            x,_,done,stop,info=env.step(a)
            if done or stop: break
        assert row["success"]==info["is_success"] and row["steps"]==len(images)
    video=RUN/"videos"
    video.mkdir(exist_ok=True)
    file=video/((prefix+"_" if prefix!="final" else "")+name+"_"+str(seed))
    iio.mimsave(str(file)+".mp4",images,fps=20,macro_block_size=1)
    np.savetxt(str(file)+".csv",np.array(trace),delimiter=",",fmt="%.6f",
               header="step,hand_x,hand_y,hand_z,cup_x,cup_y,cup_z,left,right,dxy,dx,dy,dz,jaw",comments="")
    grid=Image.new("RGB",(6*168,184))
    draw=ImageDraw.Draw(grid)
    for i,step in enumerate([0,52,70,100,119,len(images)-1]):
        step=min(step,len(images)-1)
        grid.paste(Image.fromarray(images[step]).resize((168,168)),(168*i,16))
        draw.text((168*i+1,0),str(step),fill="white")
    grid.save(str(file)+".png")
    trace=np.array(trace)
    print(name,seed,len(trace),trace[:,6].max(),trace[:,9].min(),trace[-1,4:10],flush=True)

if __name__=="__main__":
    for name in sys.argv[1:]:
        inspect(*name.split(":"))
