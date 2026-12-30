"""Run one full evaluation with contact diagnostics per model and scene."""
from contact_eval import measure
from protocol import RUN, expert
import sys


def run(key):
    model, scene = key.split("/")
    path=expert() if model=="rl" else RUN/"context"/model/"best.ts"
    measure(path, f"ridge_{model}_{scene}", 90000, 50, scene)


if __name__=="__main__":
    for key in sys.argv[1:]:
        run(key)
