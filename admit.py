from protocol import score,write,sha256,RUN
from pathlib import Path
import sys
import json
ck = Path("runs",sys.argv[1],"last.zip")
successes = score(ck, "PPO_"+sys.argv[1])
if successes<40:
    raise SystemExit("Admission failed")
scores={k:json.loads((RUN/"measure"/f"PPO_{k}.json").read_text())["successes"] for k in (("A","B","dual") if sys.argv[1]=="gentle" else ("A","B"))}
write(RUN/"selection.json",{**scores,"C":successes,"expert":str(ck),"sha256":sha256(ck)})
