"""Run an offline, budget-matched wake forecasting study."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import platform
from time import perf_counter

import matplotlib
import numpy as np
import scipy
import torch

from .data import SHA256, URL, load
from .experiment import trial
from .report import aggregate, plot


def write_csv(file, rows):
    with file.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--source", choices=("cylinder", "synthetic"), default="cylinder")
    p.add_argument("--cache", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, required=True, help="New output directory")
    p.add_argument("--history", type=int, default=6)
    p.add_argument("--horizon", type=int, default=5)
    p.add_argument("--budget", type=int, default=8)
    p.add_argument("--noise", type=float, default=0.10, help="Sensor noise SD / train SD")
    p.add_argument("--epsilon", type=float, default=0.10, help="Validation NRMSE target")
    p.add_argument("--members", type=int, default=5)
    p.add_argument("--steps", type=int, default=400, help="Optimizer steps per model")
    p.add_argument("--seeds", type=int, nargs="+", default=[17, 37, 73, 101, 137])
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--no-checkpoints", action="store_true")
    a = p.parse_args(argv)
    if a.out.exists():
        p.error(f"Result directory already exists: {a.out}. Specify a new --out.")
    if not 1 <= a.budget <= 24 or a.steps < 1 or a.members < 2:
        p.error("Set budget in [1,24], steps >= 1 and members >= 2")
    if min(a.seeds) < 0 or len(set(a.seeds)) != len(a.seeds):
        p.error("Seeds must be distinct nonnegative integers.")
    if not np.isfinite([a.epsilon, a.noise]).all() or min(a.epsilon, a.noise) < 0:
        p.error("Expected finite, nonnegative noise and epsilon")
    return a


def main(argv=None):
    a = parse(argv)
    device = "cuda" if a.device == "auto" and torch.cuda.is_available() else a.device
    device = "cpu" if device == "auto" else device
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    start = perf_counter()
    print(f"Source={a.source}, train={device}, replay=cpu, PyTorch={torch.__version__}", flush=True)
    series = load(a.source, a.cache)
    loaded = perf_counter()
    if min(a.history, a.horizon) < 1 or a.history + a.horizon >= len(series.time)//5:
        raise ValueError("Use positive history, horizon with H+L < 40.")
    a.out.mkdir(parents=True)
    config = {k: v for k, v in vars(a).items() if k not in ("out", "cache")}
    files = sorted(Path(__file__).parent.glob("*.py"))
    meta = dict(config=config, training_device=device, source_sha256=SHA256 if a.source == "cylinder" else None,
                source_url=URL if a.source == "cylinder" else None,
                code_sha256={f.name: sha256(f.read_bytes()).hexdigest() for f in files},
                versions=dict(python=platform.python_version(), numpy=np.__version__,
                              scipy=scipy.__version__, torch=str(torch.__version__),
                              matplotlib=matplotlib.__version__),
                load_s=loaded-start, frame_dt=float(np.diff(series.time)[0]),
                frames=len(series.time), reference_xy=series.reference.tolist(),
                target_points=series.target_n, trials=[])
    write_csv(a.out / "sensors.csv", [
        dict(action=i, x=x, y=y, component="uv"[int(c)])
        for i, (x, y, c) in enumerate(series.layout)])
    scores, validation, predictions, training = [], [], [], []
    for seed in a.seeds:
        print(f"Training seed {seed} ...", flush=True)
        results, val, rows, info, losses = trial(series, a, seed, device)
        meta["trials"].append(info)
        scores.extend(results)
        validation.extend(val)
        predictions.extend(rows)
        training.extend(losses)
        stop = results[-1]
        print(f"  adaptive: mean extra {stop['extra']:.2f}, test NRMSE {stop['nrmse']:.4f}", flush=True)
    summary = aggregate(scores)
    for name, rows in (("summary", summary), ("test", scores), ("validation", validation),
                       ("predictions", predictions), ("training", training)):
        write_csv(a.out / f"{name}.csv", rows)
    plot(summary, predictions, series, a)
    meta["wall_s"] = perf_counter()-start
    (a.out / "manifest.json").write_text(json.dumps(meta, indent=2, allow_nan=False)+"\n")
    print(f"Results: {a.out} ({meta['wall_s']:.1f} s)", flush=True)


if __name__ == "__main__":
    main()
