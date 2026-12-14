"""Time uniform grids and four equal-area patch policies from one developed wake."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import platform
import random
import shutil
import subprocess
import sys
from time import perf_counter

import numpy as np
import scipy

from .channel import library, FRAME, SPEED
from .cylinder import prelude, run, save_trial, summary
from .local_focus import ACTIONS, LEAD, fronts

SOURCES = ("channel.cpp", "channel.py", "cylinder.py", "local_focus.py",
           "phase.py", "data.py", "cylinder_bench.py")


def write_rows(path, rows):
    keys = dict.fromkeys(k for row in rows for k in row)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(keys), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def environment():
    compiler = shutil.which("c++") or shutil.which("clang++") or shutil.which("g++")
    cpu = platform.machine()
    if Path("/proc/cpuinfo").is_file():
        cpu = next((s.partition(":")[2].strip() for s in Path("/proc/cpuinfo").read_text().splitlines()
                    if s.startswith("model name")), cpu)
    return dict(platform=platform.system(), machine=cpu, python=sys.version.split()[0],
                compiler=subprocess.check_output([compiler,"--version"],text=True).splitlines()[0],
                numpy=np.__version__, scipy=scipy.__version__)


def log_decisions(trial):
    records = []
    for tiles, decision in zip(trial.maps, trial.decisions):
        k = decision["frame"]
        # The decision precedes frame k. The entry at index k+LEAD-1 is at t+LEAD.
        records.append(dict(method=trial.name, **decision,
                            future_probe=float(trial.probes[k+LEAD-1]),
                            mask="".join(str(int(b)) for b in tiles.flat)))
    return records


def bench(out, d=20, repeats=3, budget=24, frames=200, discard=80, spin=1000, samples=160,
          reference_d=None, seed=142):
    ref_d = reference_d or 3*d
    if (d not in (10,20) or ref_d <= 2*d or ref_d > 100 or ref_d % 10 or repeats < 1
            or frames % LEAD or discard < 0 or frames-discard < 120 or samples < 80 or spin < 400):
        raise ValueError("Check grid, repeats, even duration, spin-up and scoring window (>=120).")
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Use an empty directory: {out}")
    out.mkdir(parents=True, exist_ok=True)
    fronts(budget)
    tic = perf_counter()
    library()
    compile_s = perf_counter()-tic
    meta = environment()
    print("Collecting training history on the coarse grid", flush=True)
    start = prelude(d, spin, samples)
    print(f"Starting uniform {ref_d} reference, excluded from paired timings", flush=True)
    ref = run(start, "uniform", ref_d, frames)
    scores = {ref.name:summary(ref, ref, discard)}
    save_trial(ref, out/f"{ref.name}.npz")
    print(f"Reference {ref.elapsed:.3f} s, St {scores[ref.name]['st']:.6f}", flush=True)
    cases = [("uniform", i) for i in range(d,2*d+1,10)]
    cases += [(m, d) for m in ("fixed", "reactive", "raw", "world")]
    for mode, size in cases:
        run(start, mode, size, 4, budget)
    rng = random.Random(seed)
    times, decisions = [], []
    for repeat in range(1,repeats+1):
        order = cases.copy()
        rng.shuffle(order)
        for pos,(mode,size) in enumerate(order,1):
            trial = run(start, mode, size, frames, budget)
            key = trial.name
            result = summary(trial, ref, discard)
            if key in scores and result != scores[key]:
                raise RuntimeError(f"Repeated numerical result differs for {key}")
            if repeat == 1:
                save_trial(trial, out/f"{key}.npz")
                decisions.extend(log_decisions(trial))
                scores[key] = result
            times.append(dict(repeat=repeat, position=pos, method=key, seconds=trial.elapsed,
                              solver_s=trial.dynamics, controller_s=trial.control))
            print(f"{repeat}/{repeats} {key:12} {trial.elapsed:8.3f} s   "
                  f"L2 {result['wake_l2']:.3%}   changes {result['remaps']}", flush=True)
    records = []
    for key, row in scores.items():
        ts = [r for r in times if r["method"] == key]
        fields = {}
        if ts:
            for metric in ("seconds","solver_s","controller_s"):
                fields["median_"+metric] = float(np.median([r[metric] for r in ts]))
            fields["min_s"] = min(r["seconds"] for r in ts)
            fields["max_s"] = max(r["seconds"] for r in ts)
        records.append(dict(**row, **fields))
    write_rows(out/"times.csv",times)
    write_rows(out/"summary.csv",records)
    write_rows(out/"decisions.csv",decisions)
    manifest = dict(version="0.3.0", environment=meta, re=100, lattice_speed=SPEED,
                    base=d, reference=ref.name, reference_seconds=ref.elapsed,
                    frame_dt=FRAME, horizon=LEAD, frames=frames, discard=discard,
                    reserved_tiles=20, budget=budget, fraction=(20+budget)/4/(22*4.1),
                    actions=ACTIONS, repeats=repeats, seed=seed, warm_frames=4,
                    compile_s=compile_s, spin=spin, samples=samples, spin_s=start.spin_s,
                    collect_s=start.collect_s, fit_s=start.fit_s,
                    inferred_st=start.atlas.model.omega/(2*np.pi*FRAME),
                    source={s:digest(Path(__file__).with_name(s)) for s in SOURCES},
                    results={p.name:digest(p) for p in sorted(out.iterdir()) if p.is_file()})
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n", encoding="utf-8")
    return records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cache", help=argparse.SUPPRESS)
    p.add_argument("--d", type=int, default=20, choices=[10,20])
    p.add_argument("--reference-d", type=int)
    p.add_argument("--budget", type=int, default=24, choices=range(12,49), metavar="12..48")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--frames", type=int, default=200)
    p.add_argument("--spin", type=int, default=1000)
    p.add_argument("--discard", type=int, default=80)
    args = vars(p.parse_args())
    args.pop("cache")
    bench(**args)


if __name__ == "__main__":
    main()
