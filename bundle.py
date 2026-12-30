"""Assemble an offline copy, keeping the original run intact."""
from pathlib import Path
import json
import shutil
import zipfile
import torch
from physical_ai.rl import sha256
from protocol import PAIR, TARGET, RUN, write, expert

BASE=Path.cwd()
DEST=BASE.parent/"release"
MANIFEST=json.loads(Path("submission.example.json").read_text())
MODEL=MANIFEST["models"][0]
FIELDS={"baseline":"bc_baseline","proprio":"bc_proprio","robust":"bc_robust"}

def copy(src,dst=None):
    target=DEST/(dst if dst is not None else src)
    target.parent.mkdir(parents=True,exist_ok=True)
    if src.suffix==".json":
        text=src.read_text().replace(str(BASE)+"/","").replace(str(BASE.parent/"local")+"/","")
        target.write_text(text)
    else:
        shutil.copyfile(src,target)

def anonymise(source,target):
    # Only debug records contain paths. Keep length and all binary offsets.
    target.parent.mkdir(parents=True,exist_ok=True)
    private=str(BASE.parent).encode()
    cleaned=b"/run".ljust(len(private),b"_")
    with zipfile.ZipFile(source) as old,zipfile.ZipFile(target,"w") as new:
        for record in old.infolist():
            data=old.read(record)
            if record.filename.endswith(".debug_pkl"):
                data=data.replace(private,cleaned)
            assert b"/Users/" not in data
            new.writestr(record,data)
    info=json.loads(source.with_suffix(".json").read_text())
    assert info["sha256"]==sha256(source)
    info["evaluation_sha256"]=info["sha256"]
    info["sha256"]=sha256(target)
    write(target.with_suffix(".json"),info)
    original,exported=[torch.jit.load(str(file),map_location="cpu").eval() for file in (source,target)]
    torch.manual_seed(7)
    with torch.no_grad():
        for key,val in original.state_dict().items():
            assert torch.equal(val,exported.state_dict()[key])
        for batch in (1,4):
            original.reset()
            exported.reset()
            for step in range(270):
                rgb=torch.rand(batch,3,84,84)
                prop=torch.randn(batch,16)
                a=original(rgb,prop)
                b=exported(rgb,prop)
                assert a.shape==(batch,4) and a.dtype==torch.float32 and torch.equal(a,b)
                assert torch.isfinite(b).all() and (b.abs()<=1).all()
    return info["evaluation_sha256"],info["sha256"]

def build():
    for folder in ["physical_ai","assets","scenes","tests","scripts","data","configs","runs/measure","runs/videos","runs/scenes","runs/figures","runs/first"]:
        for path in Path(folder).rglob("*"):
            if path.is_file() and not any(p.startswith(".") or p=="__pycache__" for p in path.parts):
                if path.stem not in ("pilot","first"):
                    copy(path)
    for name in ["mac-freeze.txt","REPORT_TEMPLATE.md","REPORT.md","REPRODUCE.md","requirements-lock.txt","requirements.txt","README.md","MUJOCO_GUIDE.md","ASSIGNMENT.md",
                 "THIRD_PARTY_NOTICES.md","LICENSE","pyproject.toml","PLAN.md","submission.example.json",
                 "Dockerfile","local.sh","runs/selection.json","runs/scene.png","runs/preview.png","runs/preview2.png"]:
        copy(Path(name))
    for src in Path(".").glob("*.py"):
        copy(src)
    copy(Path("../mac-constraints.txt"),"mac-constraints.txt")
    for d in ["ppo","ppo_lower_lr","dual","bridge","context","gentle","pilot_original","pilot_low","pilot_medium"]:
        for src in (RUN/d).rglob("*"):
            if src.name in ["history.json","progress.csv","config.json","recipe_node.json","last.json","best.json","warm.json","outputs.json"]:
                copy(src,Path("training")/src.relative_to(RUN))
    for name in ["dual.log","diag.log","bridge.log"]:
        copy(Path("..")/name,Path("training")/name)
    for suffix in [".json",".zip"]:
        copy(RUN/"dual"/("last"+suffix))
    copy(Path("../gentle.log"),"training/gentle/training.log")
    for item in (RUN/"gentle").glob("step_*.json"):
        copy(item,Path("training/gentle")/item.name)
    ck=expert()
    assert sha256(ck)==json.loads(ck.with_suffix(".json").read_text())["sha256"]
    for ext in (".json",".zip"):
        copy(ck.with_suffix(ext),Path(MODEL["rl"]).with_suffix(ext))
    write(DEST/"submission.json",MANIFEST)
    selection=json.loads((RUN/"selection.json").read_text())
    write(DEST/"training/selection.json",selection)
    write(DEST/"runs/selection.json",dict(selection,expert=MODEL["rl"]))
    hashes={}
    for name in ["baseline","proprio","robust","quarter"]:
        file=Path(MODEL[FIELDS[name]]) if name in FIELDS else Path("ablation/quarter/best.ts")
        old,new=anonymise(RUN/"context"/name/"best.ts",DEST/file)
        hashes[name]=dict(measured=old,distributed=new,paths_only=True,comparison_frames=1350)
    old,new=anonymise(RUN/"previous/best.ts",DEST/"runs/previous/best.ts")
    hashes["previous"]=dict(measured=old,distributed=new,paths_only=True,comparison_frames=1350)
    write(DEST/"exports.json",hashes)
    print("Validated",len(hashes),"TorchScript exports")
    for file in DEST.rglob("*"):
        if not file.is_file() or "__pycache__" in file.parts: continue
        data=file.read_bytes()
        if (b"/Users/" in data and file.suffix!=".py") or str(Path.home()).encode() in data or b"/var/folders/" in data and file.suffix!=".py":
            print("Check",file.relative_to(DEST))
if __name__=="__main__":
    build()
