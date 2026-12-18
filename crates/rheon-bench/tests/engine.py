"""An invented engine: `engine.py <how> <share>`. Its times aren't measured. Its work is to double a number."""

import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

how, share = sys.argv[1], float(sys.argv[2])
# Each process has its own luck.
luck = random.Random(os.urandom(8))
trace, made, asked = [], None, None


def sample(i, gap_us):
    global made
    if how == "dies" and i == 5:
        sys.exit("out of luck")
    if how == "hangs" and i == 5:
        time.sleep(600)
    if how == "raises" and i == 5:
        raise ValueError("can't do sample 5")
    stale = how == "stale" and i % 2 == 1
    made = made if stale else 2 * trace[i]
    if how == "wrong" and i == len(trace) // 2:
        made += 1
    elapsed = 1e6 * share * luck.gauss(1, 0.002)
    if how == "cold" and i < 3:
        elapsed = 50e6
    if how == "waits":
        gap_us = 5000
    return {"id": i, "elapsed_ns": int(elapsed), "gap_ns": None if i == 0 else 1000 * gap_us + 7, "parts": {"route": 5}}


def answer(ask):
    global asked
    say = ask["say"]
    if say == "hello":
        return {"say": "hello", "name": how, "versions": {"python": "3"}, "device": "none"}
    if say == "prepare":
        case = ask["case"]
        if how == "not-run":
            return {"say": "not_run", "why": "no such | work"}
        if how == "floods":
            sys.stderr.write("x" * 300_000)
            sys.stderr.flush()
        trace[:] = json.loads((Path(case["inputs"]) / "trace.json").read_text())
        if how == "changes":
            mark = Path(case["inputs"]).parent / "checked"
            path = "fast" if mark.exists() else "slow"
            mark.touch()
            return {"say": "prepared", "what": {"path": path}}
        if how == "leaves":
            # A worker of its own, that nobody ends.
            pid = subprocess.Popen(["sleep", "600"]).pid
            (Path(case["inputs"]).parent / "workers").open("a").write(f"{pid}\n")
        return {"say": "prepared", "what": {"doubling": case["with"]["by"]}}
    if say in ("run", "check"):
        asked = say
        s, keep, outputs, samples = ask["samples"], ask.get("keep", []), [], []
        for i in range(s["warm_up"] + s["timed"]):
            samples.append(sample(i, s["gap_us"]))
            if i in keep:
                file = Path(ask["to"]) / f"{i}.json"
                file.write_text(json.dumps(made))
                outputs.append({"id": i, "file": str(file)})
        if say == "check" and how == "loses":
            file.unlink()
        if say == "check" and how == "twice":
            outputs[0] = outputs[1]
        if say == "check":
            return {"say": "checked", "outputs": outputs}
        if how == "short":
            samples.pop()
        return {"say": "ran", "samples": samples, "counters": {"loads": 0}}
    if how == f"ends-badly-{asked}":
        # What ran beside the samples, such as work that keeps a GPU awake, failed while they ran.
        return {"say": "failed", "why": "the GPU fell asleep"}
    return {"say": "bye"}


for line in sys.stdin:
    ask = json.loads(line)
    try:
        reply = answer(ask)
    except ValueError as error:
        reply = {"say": "failed", "why": str(error)}
    if how == "endless" and ask["say"] == "run":
        print(json.dumps(reply), flush=True)
        print(json.dumps(reply), flush=True)
        time.sleep(0.3)
        continue
    if how == "stays" and ask["say"] == "bye":
        print(json.dumps(reply), flush=True)
        time.sleep(600)
    if how == "nonsense" and ask["say"] == "run":
        print("no JSON at all", flush=True)
        continue
    print(json.dumps(reply), flush=True)
    if ask["say"] == "bye":
        break
