"""Figures and excerpts made from the distributed logs and the original LeRobot videos."""
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import av
import imageio.v2 as iio

ROOT=Path("training") if Path("training").exists() else Path("runs")
OUT=Path("runs/figures")
OUT.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,
                     "axes.edgecolor":"#9FA9B5","axes.labelcolor":"#354458",
                     "text.color":"#182C40","font.size":10,
                     "xtick.color":"#354458","ytick.color":"#354458"})

def plot_ppo():
    fig,ax=plt.subplots(1,2,figsize=(11,3.8),layout="constrained")
    rows=[]
    for f in sorted((ROOT/"ppo").glob("stage_*/progress.csv")):
        data=list(csv.DictReader(f.open()))
        rows.append((f.parent.name,float(data[-1].get("rollout/success_rate") or 0),
                     int(data[-1]["time/time_elapsed"])))
    assert len(rows)==28
    with (OUT/"ppo_stages.csv").open("w") as stream:
        writer=csv.writer(stream)
        writer.writerow(["stage","last_training_success","reported_seconds"])
        writer.writerows(rows)
    ax[0].plot(range(28),[s*100 for _,s,_ in rows],marker="o",ms=4,color="#245CBD")
    ax[0].set(xlabel="Номер стадии",ylabel="Успехи в обучающем окне, %",ylim=(-5,104))
    ax[0].set_title("A  /  Обучение с разными стартами",loc="left",weight="bold")
    for d,tag,col in [("ppo","A · 0,0002","#245CBD"),("ppo_lower_lr","B · 0,0001","#C45226")]:
        data=list(csv.DictReader((ROOT/d/"stage_027/progress.csv").open()))
        ax[1].plot([int(r["time/iterations"]) for r in data],[float(r["rollout/ep_rew_mean"]) for r in data],
                   color=col,label=tag,lw=2)
    ax[1].set(xlabel="Итерация PPO",ylabel="Средняя награда за эпизод")
    ax[1].legend(frameon=False)
    ax[1].set_title("A и B  /  Последняя стадия",loc="left",weight="bold")
    for a in ax:a.grid(axis="y",alpha=.22)
    fig.savefig(OUT/"ppo.png",dpi=150)
    plt.close(fig)

def plot_contact():
    fig,ax=plt.subplots(2,1,figsize=(10,5.8),sharex=True,layout="constrained")
    for run,label,c in [("old_robust","Первая модель","#BF481C"),("ridge_robust_base","Новая модель","#047964")]:
        data=np.genfromtxt(f"runs/videos/{run}_90000.csv",delimiter=",",names=True)[:156]
        t=data["step"]/20
        ax[0].plot(t,100*(data["cup_z"]-.448),color=c,label=label,lw=2.2)
        ax[1].plot(t,1000*(data["left"]+data["right"]),color=c,lw=2.2)
    for panel in ax:
        panel.grid(axis="y",alpha=.2)
        panel.axvspan(5.8,6.9,color="#E0E7F0",alpha=.5,zorder=-2)
    ax[0].axhline(0,ls="--",color="#788596",lw=1)
    ax[0].legend(frameon=False,ncol=2,loc="upper left")
    ax[0].set(ylabel="Относительно цели, см",ylim=(-4,32))
    ax[1].set(ylabel="Сумма ходов пальцев, мм",xlabel="Время с начала эпизода, с",xlim=(0,7.75))
    ax[0].set_title("Высота чашки и раскрытие пальцев  /  BC, старт 90000",loc="left",weight="bold")
    fig.savefig(OUT/"motion.png",dpi=150)
    plt.close(fig)


def plot_outcomes():
    labels=["Исходная","Освещение","Цвет стола","Трение"]
    fig,ax=plt.subplots(figsize=(8,3.8),layout="constrained")
    for i,(name,tag,c) in enumerate([("proprio","Обычные данные","#245CBD"),("robust","Изменённые сцены","#047964")]):
        values=[json.loads(Path(f"runs/measure/ridge_{name}_{var}.json").read_text())["successes"]
                for var in ["base","light","surface","friction"]]
        bars=ax.bar(np.arange(4)+(i-.5)*.34,values,width=.32,color=c,label=tag)
        ax.bar_label(bars,padding=2)
    ax.set_xticks(np.arange(4),labels)
    ax.set_ylim(0,55)
    ax.set_ylabel("Успехов из 50")
    ax.set_title("Одинаковые старты 90000–90049",weight="bold",loc="left")
    ax.legend(loc="upper center",bbox_to_anchor=(.5,-.10),ncol=2,frameon=False)
    fig.savefig(OUT/"scenes.png",dpi=150)
    plt.close(fig)

def demos():
    root=Path("data/ur5e/cup_plate/train")
    video=next((root/"videos").rglob("file-000.mp4"))
    rows=[json.loads(row) for row in (root/"meta/provenance.jsonl").read_text().splitlines()]
    with av.open(str(video)) as source:
        decoder=source.decode(video=0)
        for row in rows[:2]:
            frames=[next(decoder).to_ndarray(format="rgb24") for _ in range(row["length"])]
            iio.mimsave(OUT/f"train_{row['seed']}.mp4",frames,fps=20,macro_block_size=1)

if __name__=="__main__":
    plot_ppo()
    plot_contact()
    demos()
    if Path("runs/measure/ridge_proprio_friction.json").exists() and Path("runs/measure/ridge_robust_friction.json").exists():
        plot_outcomes()
