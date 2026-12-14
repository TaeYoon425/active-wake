"""Generate reusable uniform-grid solutions without evaluating a controller."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from .cylinder_bench import digest
from .inlets import HELD, LONG, SUITE, length
from .live import Restart, develop, rollout
from .regimes import Trace
from .study import CODE, ROOT, checksum
from .sweep import fingerprint

GRIDS = ("uniform20", "uniform30", "uniform40", "uniform60")
STANDARD_CODE = (*CODE, "inlets.py", "standards.py")


def configuration(name):
    spec = SUITE[name]
    frames = length(name)
    return dict(case=asdict(spec), frames=frames, start=116.,
                inlet={str(d): checksum(spec.trace(116., d, frames)) for d in (20, 30, 40, 60)},
                spin_inlet=checksum(spec.trace(0., 20, 1160)),
                source={k: digest(ROOT/k) for k in STANDARD_CODE})


def compute(name, folder=None):
    case = SUITE[name]
    meta = configuration(name)
    if folder is not None:
        folder = Path(folder)/name
        label = folder/"inputs.json"
        if label.exists():
            record = json.loads(label.read_text())
            if record["config"] != meta:
                raise ValueError("Stale inlet or source")
            initial = np.load(folder/"initial.npy", allow_pickle=False)
            traces = {m: Trace.load(folder/(m+".npz")) for m in GRIDS}
            if (record["initial"] != checksum(initial) or
                    record["traces"] != {m: fingerprint(t) for m, t in traces.items()}):
                raise ValueError("Cached numerical data changed")
            return Restart(case, initial, [], record["spin_s"], record["collect_s"]), traces
        folder.mkdir(parents=True, exist_ok=True)
    start = develop(case)
    start.past.clear()
    traces = {m: rollout(start, m, length(name)).trace for m in GRIDS}
    if folder is not None:
        np.save(folder/"initial.npy", start.initial)
        for m, t in traces.items():
            t.save(folder/(m+".npz"))
        record = dict(config=meta, initial=checksum(start.initial), spin_s=start.spin_s,
                      collect_s=start.collect_s, traces={m: fingerprint(t) for m, t in traces.items()})
        label.write_text(json.dumps(record, indent=2, allow_nan=False)+"\n")
    return start, traces


def prepare(args):
    name, folder = args
    print("Starting", name, flush=True)
    compute(name, folder)
    print("Prepared", name, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", type=Path, required=True)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--cases", choices=SUITE, nargs="+", default=[*HELD, *LONG])
    args = p.parse_args()
    if len(set(args.cases)) != len(args.cases):
        p.error("Duplicate inlet")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(prepare, [(k, args.directory) for k in args.cases]))
