"""Package sampled flow fields and unrounded error records in one offline HTML file."""
import argparse
import base64
import csv
import json
from pathlib import Path

import numpy as np


def records(folder, stem, name):
    with (folder/f"{stem}.csv").open() as f:
        return [r for r in csv.DictReader(f) if r["case"] == name]


def pack(folder, name):
    row, = records(folder, "summary", name)
    scores = {r["method"]: r for r in records(folder, "scores", name)}
    primary = "resolved" if "resolved" in scores else "transport"
    secondary = "transport" if primary == "resolved" else "world"
    parent = int(row.get("parent", 20))
    beginning, count = 80, int(row["frames"])
    # Every fifth frame, ending with the last one. Full temporal diagnostics
    # use the original CSV series, independent of display quantization.
    selection = slice(beginning+4, count, 5)
    with np.load(folder/f"{name}_reference.npz") as z:
        ref = z["wake"][selection].astype(float)
    with np.load(folder/f"{name}_{primary}.npz") as z:
        wake = z["wake"][selection].astype(float)
        lanes = (np.rint(z["masks"][selection].sum(axis=2)*parent/20)*20/parent).tolist()
    with np.load(folder/f"{name}_predictions.npz") as z:
        guess = z["wake"][selection].astype(float)
    dt = np.linalg.norm(wake-ref, axis=-1)
    layers = np.stack([.5+.5*a[..., 1] for a in (ref, wake, guess)] + [dt/.04], axis=1)
    codes = np.rint(np.clip(layers, 0., 1.)*255).astype("u1")
    encoded = base64.b64encode(codes.tobytes()).decode("ascii")
    sample = records(folder, "samples", name)
    curves = {m: [np.sqrt(float(s["squared_error"])/float(s["squared_reference"]))*100
                  for s in sample if s["method"] == m] for m in (secondary, primary, row["baseline"]) if m}
    return dict(primary=primary, secondary=secondary, parent=parent, info=row, scores=scores, lanes=lanes, pixels=encoded, curves=curves)


def export(dirs, target, cases=None):
    data = {}
    for folder in dirs:
        with (folder/"summary.csv").open() as f:
            for r in csv.DictReader(f):
                name = r["case"]
                if cases and name not in cases:
                    continue
                if name in data:
                    raise ValueError("Repeated inlet")
                data[name] = pack(folder, name)
    if not data or (cases and set(data) != set(cases)):
        raise ValueError("No data or missing cases")
    base = Path(__file__).with_name("inspector.html").read_text()
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    target.write_text(base.replace("__RESULTS__", payload), encoding="utf-8")
    print("Saved", target, len(data), "inlets")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dirs", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cases", nargs="+")
    args = parser.parse_args()
    export(args.dirs, args.out, args.cases)
