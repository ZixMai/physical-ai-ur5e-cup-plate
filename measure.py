"""Final tables after fixing the training procedure. No tuning on this seed."""
import sys
import time
from protocol import *
from temporal_bc import train

def ready(prefix):
    for split,n in [("train",100),("val",20)]:
        root=DATA/(prefix+split)
        for _ in range(600):
            if (root/"manifest.json").exists() and json.loads((root/"manifest.json").read_text())["accepted"]==n:
                break
            time.sleep(5)
        else:
            raise TimeoutError(root)
    time.sleep(5)

def measure(model,variant):
    ck=expert() if model=="rl" else RUN/TARGET/model/"best.ts"
    params=None if variant=="base" else json.loads((CONFIG/f"test_{variant}.json").read_text())
    score(ck,f"final_{model}_{variant}",60000,params)

if __name__=="__main__":
    for job in sys.argv[1:]:
        if job in ("clean","augmented"):
            ready("" if job=="clean" else "augmented_")
            for name in (["baseline","proprio","quarter"] if job=="clean" else ["robust"]):
                if not (RUN/TARGET/name/"last.ts").exists():
                    train(name)
        else:
            model,variant=job.split("/")
            measure(model,variant)
