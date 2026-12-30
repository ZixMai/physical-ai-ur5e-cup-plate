"""Calibrate observation scales using separate starts. Short trials are diagnostic."""
from ridge_bc import fit, RUN, DATA, json, time, sys
from contact_eval import measure

scales = {"original":(.006,.025), "low":(.0015,.008), "medium":(.003,.015)}


def run(name):
    split = "augmented_train" if name=="robust" else "train"
    root = DATA/split
    for _ in range(160):
        if (root/"manifest.json").exists() and json.loads((root/"manifest.json").read_text())["accepted"]==100:
            time.sleep(4)
            break
        time.sleep(3)
    else:
        raise TimeoutError(split)
    for tag,(rgb,prop) in scales.items():
        fit(name,rgb,prop,"pilot_"+tag)
        measure(RUN/("pilot_"+tag)/name/"best.ts","pilot_"+tag+"_"+name,50000,8,limit=195)


if __name__=="__main__":
    run(sys.argv[1])
