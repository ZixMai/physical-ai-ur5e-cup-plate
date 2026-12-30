"""Эксперименты с исходным API. Запуск из корня проекта через bash local.sh."""
from pathlib import Path
import json
import shutil
import sys
import time
import torch

from physical_ai.evaluate import checkpoint_policy, evaluate, save_result
from physical_ai.train_curriculum import dependency_order, run_recipe
from physical_ai.rl import sha256
from physical_ai.data import collect

PAIR = ("ur5e", "cup_plate")
TARGET = "/".join(PAIR)
RUN = Path("runs")
DATA = Path("data") / TARGET
CONFIG = Path("configs")
torch.set_num_threads(1)

def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")

def scene(kind, value):
    if kind == "light":
        return {"light":{"key_light":{"diffuse":[value]*3}}}
    if kind == "surface":
        return {"geom":{"table_top":{"rgba":[value, value*0.94, value*0.81, 1]}}}
    if kind == "friction":
        return {"geom":{"table_top":{"friction":[value, 0.01, 0.001]}}}
    raise ValueError(kind)

def bank():
    levels = {"train":(0.65,0.49,1.15), "validation":(0.70,0.54,1.10), "test":(0.59,0.44,1.2)}
    for group, values in levels.items():
        subset = [scene(k,v) for k,v in zip(("light","surface","friction"),values)]
        write(CONFIG/f"{group}_bank.json", subset)
        for k, variant in zip(("light","surface","friction"),subset):
            write(CONFIG/f"{group}_{k}.json", variant)
    base = json.loads((CONFIG/"ppo_calibrated.json").read_text())
    last = dependency_order(base, TARGET)[-1]
    assert last["id"] == "stage_027" and last["train"]["learning_rate"] == 0.0002
    last["train"]["learning_rate"] = 0.0001
    write(CONFIG/"ppo_lower_lr.json", base)

def score(file, name, seed=50000, params=None, n=50, videos=None):
    kind = "rl" if file.suffix == ".zip" else "bc"
    dest = RUN/"measure"/(name + ".json")
    if dest.exists():
        r = json.loads(dest.read_text())
        assert r["checkpoint_sha256"] == sha256(file) and r["parameters"] == (params or {})
        assert [row["seed"] for row in r["episodes"]] == list(range(seed, seed+n))
        return r["successes"]
    print("Оценка", name, seed, n, flush=True)
    policy, obs, meta = checkpoint_policy(file, kind, *PAIR)
    r = evaluate(*PAIR, policy, obs, range(seed,seed+n), params, video_dir=videos)
    r.update(checkpoint=str(file), kind=kind, checkpoint_sha256=meta["sha256"])
    save_result(r, dest)
    print("Результат", name, r["successes"], "/", n, flush=True)
    return r["successes"]

def choose():
    root = RUN/"ppo"
    while not (root/"outputs.json").exists():
        time.sleep(20)
    a = root/"experts"/TARGET/"last.zip"
    ha = score(a, "PPO_A")
    bdir = RUN/"ppo_lower_lr"
    recipe = CONFIG/"ppo_lower_lr.json"
    # Переиспользуем только неизменённые стадии. Родительские хеши проверит run_recipe.
    for node in dependency_order(json.loads(recipe.read_text()), TARGET)[:-1]:
        folder = node["id"]
        dest = bdir/folder
        dest.mkdir(exist_ok=True, parents=True)
        for file in ("last.json", "last.zip", "recipe_node.json"):
            if not (dest/file).exists():
                shutil.copyfile(root/folder/file, dest/file)
    b = run_recipe(recipe, TARGET, bdir)
    hb = score(b, "PPO_B")
    if max(ha,hb) < 40:
        raise RuntimeError(f"Недостаточно успехов, сбор исключён. A={ha}, B={hb}")
    selected = b if ha < 40 or hb >= ha+5 else a
    write(RUN/"selection.json", {"A":ha,"B":hb,"expert":str(selected.relative_to(Path.cwd()) if selected.is_absolute() else selected),"sha256":sha256(selected)})

def expert():
    item = json.loads((RUN/"selection.json").read_text())
    path = Path(item["expert"])
    assert sha256(path) == item["sha256"]
    return path

def collect_split(name, n, seed, group=None):
    ck = expert()
    dest = DATA/name
    if (dest/"meta/info.json").exists():
        assert json.loads((dest/"meta/info.json").read_text())["total_episodes"] == n
        assert all(json.loads(row)["expert_sha256"] == sha256(ck) for row in (dest/"meta/provenance.jsonl").read_text().splitlines())
        return
    variants = None
    if group:
        variants = json.loads((CONFIG/f"{group}_bank.json").read_text())
        for i, params in enumerate(variants):
            assert score(ck, f"RL_{group}_{i}", 50000, params) >= 40
    print("Сбор",name,flush=True)
    collect(*PAIR, ck, dest, n, seed, n*5, scene_bank=variants)

if __name__ == "__main__":
    for job in sys.argv[1:]:
        if job == "plan":
            bank()
        elif job == "select":
            choose()
        elif job == "clean":
            collect_split("train", 100, 1000)
            collect_split("val", 20, 10000)
        elif job == "augment":
            collect_split("augmented_train", 100, 20000, "train")
            collect_split("augmented_val", 20, 30000, "validation")
        else:
            raise ValueError(job)
