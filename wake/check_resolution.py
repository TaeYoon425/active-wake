"""Separate the retrospective 30/60 experiment from the nine new confirmation runs."""
import argparse
import csv
import json
from pathlib import Path
import random
from statistics import median
from time import perf_counter

import numpy as np

from .cylinder_bench import digest, environment, write_rows
from .driven import observe
from .generalize import SOURCES, UNIFORM, baseline, forecast_rows, frames, qualifies, skill
from .guided import integrate
from .inlets import Disturbance, FAMILIES, HELD, LONG, SUITE, length
from .live import Restart, develop, rollout, warmup
from .regimes import LIMITS, Trace, errors
from .resolution import parent_resolution, resolve
from .standards import GRIDS
from .study import ROOT, checksum
from .sweep import fingerprint, passed

FRESH = {f"check_{family}{re}": Disturbance(re, family, 700007+10000*i+10*re)
         for i, family in enumerate(FAMILIES) for re in (70, 100, 130)}
RETRO = {**HELD, **LONG}
CODE = (*SOURCES, "resolution.py", "check_resolution.py")
METHODS = (*UNIFORM, "transport", "resolved")


def load_previous(folder, name):
    meta = json.loads((folder/"manifest.json").read_text())
    case = SUITE[name]
    info = meta["cases"][name]
    if (meta["source"] != {k: digest(ROOT/k) for k in SOURCES}
            or info["drive_sha256"] != checksum(case.trace(116., 60, length(name)))):
        raise ValueError("Changed source or forcing")
    initial = np.load(folder/f"{name}_initial.npy", allow_pickle=False)
    with (folder/"scores.csv").open() as f:
        hashes = {r["method"]: r["trace_sha256"] for r in csv.DictReader(f) if r["case"] == name}
    traces = {m: Trace.load(folder/f"{name}_{m}.npz") for m in (*UNIFORM, "transport", "reference")}
    hashes["reference"] = info["reference_sha256"]
    if (checksum(initial) != info["initial_sha256"]
            or any(fingerprint(t) != hashes[m] for m, t in traces.items())):
        raise ValueError("Changed parent data")
    return Restart(case, initial, [], 0., 0.), traces


def balanced(name, grid, parent, repeats):
    names = [grid or "uniform30", "resolved"]
    if parent == 30:
        names.append("transport")
    rng = random.Random(FRESH[name].seed)
    for r in range(repeats):
        if r % len(names) == 0:
            rng.shuffle(names)
        yield names[:]
        names = names[1:]+names[:1]


def time_runs(name, start, scores, pred_hash, repeats):
    base = baseline(scores)
    parent = parent_resolution(start.case.reynolds, 200)
    def call(m, n):
        if m == "resolved":
            return resolve(start, n)
        if m == "transport":
            return integrate(start, n)
        return rollout(start, m, n)
    values = []
    for i, order in enumerate(balanced(name, base, parent, repeats), 1):
        if i == 1:
            for method in order:
                call(method, 10)
        for pos, method in enumerate(order, 1):
            tick = perf_counter()
            result = call(method, 200)
            elapsed = perf_counter()-tick
            if (fingerprint(result.trace) != scores[method]["trace_sha256"] or
                    (method == "resolved" and checksum(result.predictions) != pred_hash)):
                raise ArithmeticError("Timed trajectories changed")
            values.append(dict(case=name, method=method, repeat=i, position=pos,
                               total_s=elapsed, control_s=result.trace.control, fit_s=result.fit_s,
                               remap_s=result.remap_s, decision_s=result.decision_s,
                               spin_s=start.spin_s+start.collect_s))
            print(name, i, method, round(elapsed, 3), flush=True)
    return values


def comparison(scores, times):
    base = baseline(scores)
    item = scores["resolved"]
    strict = qualifies(item, scores.get(base))
    out = dict(baseline=base or "", strict=strict, passed=item["passed"],
               wake_l2=item["wake_l2"], transport_wake=scores["transport"]["wake_l2"],
               transport_passed=scores["transport"]["passed"], tail_wake=item["tail_wake_l2"],
               tail_passed=item["tail_passed"])
    if times:
        def values(m):
            return [r["total_s"] for r in times if r["method"] == m]
        u, v = values(base or "uniform30"), values("resolved")
        a, b = median(u), median(v)
        spin = times[0]["spin_s"]
        out.update(uniform_s=a, resolved_s=b, transport_s=median(values("transport") or v),
                   spin_s=spin, fit_s=median(r["fit_s"] for r in times if r["method"] == "resolved"))
        if base and item["passed"]:
            out.update(ratio=a/b, from_rest=(spin+a)/(spin+b),
                       wins=sum(x > y for x, y in zip(u, v)))
            if strict:
                out["strict_ratio"] = a/b
    return out


def confirm(out, previous=None, arrays=False, cases=None, repeats=3):
    retrospective = previous is not None
    suite = RETRO if retrospective else FRESH
    if cases is None:
        cases = tuple(suite)
    if (not cases or len(set(cases)) != len(cases) or not set(cases) <= set(suite)
            or type(repeats) is not int or repeats < 0):
        raise ValueError("Invalid split, cases or repeat count")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("Use a new output directory")
    warmup()
    manifest = dict(retrospective=retrospective, limits=LIMITS, discard=80, reference_d=60,
                    source={k: digest(ROOT/k) for k in CODE}, environment=environment(), cases={})
    tables = dict(summary=[], scores=[], samples=[], times=[], forecast=[], masks=[])
    for name in cases:
        print("Preparing", name, flush=True)
        case = suite[name]
        count = length(name) if retrospective else 200
        parent = parent_resolution(case.reynolds, count)
        if retrospective:
            folder = Path(previous)/("stress" if name in LONG else "held")
            start, traces = load_previous(folder, name)
        else:
            start = develop(case)
            traces = {m: rollout(start, m, count).trace for m in GRIDS}
            traces["reference"] = traces.pop("uniform60")
            traces["transport"] = integrate(start, count).trace
        ref = traces.pop("reference")
        run = resolve(start, count)
        traces["resolved"] = run.trace
        if parent == 20 and fingerprint(run.trace) != fingerprint(traces["transport"]):
            raise ArithmeticError("The low-resolution branch changed")
        if arrays:
            ref.save(out/f"{name}_reference.npz")
            np.save(out/f"{name}_initial.npy", start.initial)
            np.savez_compressed(out/f"{name}_predictions.npz", wake=run.predictions)
        scores = {}
        for m in METHODS:
            tr = traces[m]
            if arrays:
                tr.save(out/f"{name}_{m}.npz")
            err = errors(tr, ref)
            end = errors(tr, ref, count-(120 if name in LONG else 60))
            scores[m] = dict(case=name, method=m, **err, passed=passed(err),
                             tail_wake_l2=end["wake_l2"], tail_passed=passed(end),
                             trace_sha256=fingerprint(tr))
            tables["samples"].extend(frames(name, m, tr, ref))
        for i, mask in enumerate(run.trace.masks):
            widths = [round(v*parent/20) for v in mask.sum(1)]
            tables["masks"].append(dict(case=name, frame=i, parent=parent,
                                        **{f"lane{j}": w for j,w in enumerate(widths)}))
        tables["scores"].extend(scores.values())
        data = list(forecast_rows(name, observe(start.initial), run.trace.wake, run.predictions, ref.wake))
        tables["forecast"].extend(data)
        pred_hash = checksum(run.predictions)
        n = repeats if not retrospective and case.profile == "rapid" else 0
        times = time_runs(name, start, scores, pred_hash, n) if n else []
        tables["times"].extend(times)
        report = dict(case=name, **vars(case), parent=parent, frames=count,
                      **comparison(scores, times), **skill(data))
        tables["summary"].append(report)
        manifest["cases"][name] = dict(**vars(case), frames=count, parent=parent, repeats=n,
                                       initial_sha256=checksum(start.initial), prediction_sha256=pred_hash,
                                       drive_sha256=checksum(case.trace(116., 60, count)),
                                       reference_sha256=fingerprint(ref))
        print(name, f"{parent}/{2*parent}", f"error {report['wake_l2']:.3%}",
              "pass", report["passed"], "strict", report["strict"], flush=True)
    for key, records in tables.items():
        if records:
            write_rows(out/f"{key}.csv", records)
    manifest["results"] = {p.name: digest(p) for p in sorted(out.glob("*.csv"))}
    (out/"manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False)+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--previous", type=Path, help="Replay archived held/ and stress/ arrays")
    parser.add_argument("--arrays", action="store_true")
    parser.add_argument("--cases", nargs="+")
    parser.add_argument("--repeats", type=int, default=3)
    confirm(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
