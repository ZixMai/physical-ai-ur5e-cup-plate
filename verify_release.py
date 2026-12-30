"""Offline release checks. Run from the extracted directory with Python 3.12."""
from pathlib import Path
import csv
import hashlib
import json
import re
import sys


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def check_contacts(result):
    rows=result["episodes"]
    for row in rows:
        lag=row["contact_to_release_ms"]
        expected=(row["success"] and lag is not None and lag>=0 and
                  row["contact_vz_abs"]<.1 and row["rim"] is False)
        assert row["gentle"]==expected
    assert sum(row["gentle"] for row in rows)==result["gentle_count"]
    import statistics
    for field in ("contact_vz_abs","release_mm","contact_to_release_ms","xy_mm"):
        values=[r[field] for r in rows if r[field] is not None]
        assert result[field]==dict(n=len(values),median=statistics.median(values),
                                   min=min(values),max=max(values))


def check():
    files=Path("SHA256SUMS")
    if files.exists():
        for line in files.read_text().splitlines():
            expected,name=line.split("  ",1)
            assert digest(Path(name))==expected,name
    manifest=read("submission.json")
    assert manifest["schema"]==1 and len(manifest["models"])==1
    model=manifest["models"][0]
    assert (model["robot"],model["task"])==("ur5e","cup_plate")
    exports=read("exports.json")
    checks={}
    for name in ["rl","baseline","proprio","robust","quarter"]:
        file=Path("ablation/quarter/best.ts" if name=="quarter" else model["rl" if name=="rl" else "bc_"+name])
        meta=read(file.with_suffix(".json"))
        assert digest(file)==meta["sha256"]
        if name!="quarter":
            result=read("selfcheck/"+name+".json")
            assert result["checkpoint_sha256"]==digest(file) and result["n"]==1
        if name=="rl":
            checks[name]=digest(file)
        else:
            assert exports[name]["distributed"]==digest(file)
            checks[name]=exports[name]["measured"]
            assert checks[name]==meta["evaluation_sha256"]
            assert meta["use_proprio"]==(name!="baseline")
            assert len(meta["train_episode_keys"])==(25 if name=="quarter" else 100)
            assert len(meta["val_episode_keys"])==20
    counts=0
    used=set()
    for part,n in [("train",100),("val",20),("augmented_train",100),("augmented_val",20)]:
        root=Path("data/ur5e/cup_plate")/part
        table=[json.loads(line) for line in (root/"meta/provenance.jsonl").read_text().splitlines()]
        records=read(root/"manifest.json")
        info=read(root/"meta/info.json")
        assert n==len(table)==info["total_episodes"]==records["accepted"]==len(records["attempts"])
        assert info["total_frames"]==sum(m["length"] for m in table)
        assert [x["seed"] for x in records["attempts"] if x["success"]]==[x["seed"] for x in table]
        for i,row in enumerate(table):
            assert row["episode_index"]==i and row["expert_sha256"]==checks["rl"]
            assert row["source"]=="ppo" and row["success"] and row["seed"] not in used
            used.add(row["seed"])
        assert any((root/"data").rglob("*.parquet")) and any((root/"videos").rglob("*.mp4"))
        counts+=info["total_frames"]
    assert len(used)==240 and counts==33680,(len(used),counts)
    for folder in ["train","validation"]:
        for i,params in enumerate(read(f"configs/{folder}_bank.json")):
            r=read(f"runs/measure/RL_{folder}_{i}.json")
            assert r["successes"]>=40 and r["parameters"]==params and r["checkpoint_sha256"]==checks["rl"]
    trials=0
    for name,tag in checks.items():
        for scene in (["base"] if name in ["baseline","quarter"] else ["base","light","surface","friction"]):
            file=Path(f"runs/measure/ridge_{name}_{scene}.json")
            result=read(file)
            assert result["parameters"]==({} if scene=="base" else read(f"configs/holdout_{scene}.json"))
            assert result["checkpoint_sha256"]==tag
            assert result["n"]==50 and result["max_steps"]==1000
            assert result["runtime_provenance"]["environment_sha256"]==digest(Path("physical_ai/env.py"))
            with file.with_suffix(".csv").open() as f:
                rows=list(csv.DictReader(f))
            assert [int(r["seed"]) for r in rows]==list(range(90000,90050))
            assert not used.intersection(int(r["seed"]) for r in rows)
            assert len(result["episodes"])==len(rows)
            assert all((csvrow["success"]=="True")==row["success"] and
                       int(csvrow["seed"])==row["seed"] and int(csvrow["steps"])==row["steps"]
                       for row,csvrow in zip(result["episodes"],rows))
            assert sum(r["success"] for r in result["episodes"])==result["successes"]
            check_contacts(result)
            assert result["gentle_count"]==result["successes"]==50
            trials+=len(rows)
    assert trials==700
    assert digest(Path(read("runs/selection.json")["expert"]))==checks["rl"]
    assert digest(Path("runs/previous/best.ts"))==exports["previous"]["distributed"]
    for name,tag,n,seed in [
            ("old_rl",digest(Path("runs/dual/last.zip")),50,90000),
            ("old_robust",exports["previous"]["measured"],50,90000),
            ("extra_robust",checks["robust"],100,120000)]:
        result=read("runs/measure/"+name+".json")
        assert result["checkpoint_sha256"]==tag
        assert [x["seed"] for x in result["episodes"]]==list(range(seed,seed+n))
        check_contacts(result)
        assert sum(r["success"] for r in result["episodes"])==result["successes"]
        trials+=n
    assert trials==900
    for doc in [Path(manifest["report"]),Path("REPRODUCE.md")]:
        for href in re.findall(r"\]\(([^)]+)\)",doc.read_text()):
            assert Path(href).exists(),href
    print("OK",len(checks),"models including ablation,",len(used),"episodes,",counts,"frames,",trials,"evaluation rollouts")


if __name__=="__main__":
    check()
