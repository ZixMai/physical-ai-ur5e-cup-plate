"""Short runs through the unmodified evaluator using the distributed weights."""
from protocol import PAIR, checkpoint_policy, evaluate, save_result, Path, json


if __name__=="__main__":
    row=json.loads(Path("submission.json").read_text())["models"][0]
    for name in ("rl","baseline","proprio","robust"):
        kind="rl" if name=="rl" else "bc"
        path=Path(row["rl" if name=="rl" else "bc_"+name])
        pi,obs,meta=checkpoint_policy(path,kind,*PAIR)
        result=evaluate(*PAIR,pi,obs,[80000])
        result.update(kind=kind,checkpoint=str(path),checkpoint_sha256=meta["sha256"])
        save_result(result,Path("selfcheck")/(name+".json"))
        print(name,result["successes"])
