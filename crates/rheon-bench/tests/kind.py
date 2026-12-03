"""The programs of an invented kind: `kind.py generate <case> <folder>` and `kind.py check <case> <outputs>`."""

import json
import random
import sys
import time
from pathlib import Path

what, case, to = sys.argv[1], json.loads(Path(sys.argv[2]).read_text()), Path(sys.argv[3])
if what == "generate":
    draws = random.Random(case["with"]["with"]["seed"])
    trace = [draws.randrange(10**6) for _ in range(case["with"]["samples"])]
    (to / "trace.json").write_text(json.dumps(trace[:5]))
    if case["with"]["with"].get("breaks"):
        sys.exit("half made")
    time.sleep(case["with"]["with"].get("takes", 0))
    (to / "trace.json").write_text(json.dumps(trace))
    (to / "more").mkdir()
    (to / "more" / "seed.json").write_text(json.dumps(case["with"]["with"]["seed"]))
else:
    trace = json.loads((Path(case["inputs"]) / "trace.json").read_text())
    outputs = json.loads(to.read_text())
    wrong = [o["id"] for o in outputs if json.loads(Path(o["file"]).read_text()) != 2 * trace[o["id"]]]
    print(json.dumps({"right": not wrong, "distance": float(len(wrong)), "notes": f"wrong: {sorted(wrong)}" if wrong else ""}))
