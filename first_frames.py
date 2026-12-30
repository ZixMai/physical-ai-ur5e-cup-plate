"""Recover the uncompressed initial observation from each recorded reset."""
import numpy as np
from physical_ai.env import ManipulationEnv
from protocol import PAIR, DATA, RUN, json, sha256


def recover(part):
    records=DATA/part/"meta/provenance.jsonl"
    rows=[json.loads(line) for line in records.read_text().splitlines()]
    result=[None]*len(rows)
    for param in sorted({json.dumps(x["parameters"],sort_keys=True) for x in rows}):
        with ManipulationEnv(*PAIR,parameters=json.loads(param)) as env:
            for i,row in enumerate(rows):
                if row["parameters"]==json.loads(param):
                    env.reset(seed=row["seed"])
                    result[i]=env.render()
    folder=RUN/"first"
    folder.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(folder/(part+".npz"),rgb=np.stack(result),source=sha256(records))


if __name__=="__main__":
    for split in ("train","val","augmented_train","augmented_val"):
        recover(split)
