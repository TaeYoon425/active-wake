"""Recompute both parts of the resolution study from unrounded data."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from audit_generalization import check, close, column, ensure, metrics, ok
from wake.check_resolution import (CODE, FRESH, METHODS, RETRO, UNIFORM, balanced)
from wake.cylinder_bench import digest
from wake.driven import observe
from wake.generalize import forecast_rows, frames
from wake.inlets import LONG
from wake.regimes import LIMITS, Trace
from wake.study import checksum
from wake.sweep import fingerprint


def audit(folder, arrays=False, previous=None):
    manifest = json.loads((folder/"manifest.json").read_text())
    retro = manifest["retrospective"]
    ensure(manifest["source"] == {k: digest(ROOT/"wake"/k) for k in CODE}, "Source change")
    ensure(manifest["limits"] == LIMITS and manifest["reference_d"] == 60
           and manifest["discard"] == 80, "Scoring protocol")
    suite = RETRO if retro else FRESH
    cases = manifest["cases"]
    ensure(cases and set(cases) <= set(suite), "Wrong split")
    tables = {}
    expected = ["scores", "forecast", "summary", "masks", "samples"]
    if any(m["repeats"] for m in cases.values()):
        expected.append("times")
    for stem in expected:
        path = folder/(stem+".csv")
        ensure(digest(path) == manifest["results"][path.name], "Hash for "+stem)
        with path.open() as f:
            tables[stem] = list(csv.DictReader(f))
        ensure({r["case"] for r in tables[stem]} == {k for k, m in cases.items()
               if stem != "times" or m["repeats"]}, "Unexpected cases")
    for name, info in cases.items():
        p = suite[name]
        count = 400 if name in LONG else 200
        parent = 30 if p.reynolds >= 100 or count > 200 else 20
        ensure(info["parent"] == parent and info["frames"] == count
               and all(info[k] == v for k, v in vars(p).items()), "Physical configuration")
        ensure(checksum(p.trace(116., 60, count)) == info["drive_sha256"], "Inlet")
        batch = {k: [r for r in v if r["case"] == name] for k,v in tables.items()}
        report, = batch["summary"]
        check(report, dict(parent=parent, frames=count, **vars(p)))
        rows = {r["method"]: r for r in batch["scores"]}
        ensure(set(rows) == set(METHODS) and len(rows) == len(batch["scores"]), "Missing solver")
        ensure(len(batch["samples"]) == len(rows)*(count-80), "Sample count")
        if previous and retro:
            prev = previous/("stress" if name in LONG else "held")
            m = json.loads((prev/"manifest.json").read_text())["cases"][name]
            for key in ("initial_sha256", "reference_sha256", "drive_sha256"):
                ensure(m[key] == info[key], "Retrospective input mismatch")
            with (prev/"scores.csv").open() as f:
                for r in csv.DictReader(f):
                    if r["case"] == name and r["method"] in rows:
                        ensure(r["trace_sha256"] == rows[r["method"]]["trace_sha256"], "Changed comparator")
        if parent == 20:
            ensure(rows["resolved"]["trace_sha256"] == rows["transport"]["trace_sha256"], "Low branch")
        if arrays:
            ref = Trace.load(folder/f"{name}_reference.npz")
            initial = np.load(folder/f"{name}_initial.npy", allow_pickle=False)
            ensure(fingerprint(ref) == info["reference_sha256"] and
                   checksum(initial) == info["initial_sha256"], "Array inputs changed")
        scores = {}
        reference = None
        for method, row in rows.items():
            data = [r for r in batch["samples"] if r["method"] == method]
            ensure([int(r["frame"]) for r in data] == list(range(81, count+1)), "Sample clock")
            target = np.stack([column(data, k) for k in ("squared_reference", "ref_drag", "ref_lift", "ref_probe")])
            if reference is None:
                reference = target
            np.testing.assert_array_equal(reference, target)
            v = metrics(data)
            tail = metrics(data[-120 if count == 400 else -60:])
            check(row, dict(**v, passed=ok(v), tail_wake_l2=tail["wake_l2"], tail_passed=ok(tail)))
            scores[method] = v
            if arrays:
                t = Trace.load(folder/f"{name}_{method}.npz")
                ensure(fingerprint(t) == row["trace_sha256"], "Trajectory hash")
                for stored, actual in zip(data, frames(name, method, t, ref)):
                    check(stored, actual)
                if method == "resolved":
                    tr = t
        base = next((m for m in UNIFORM if ok(scores[m])), None)
        good = ok(scores["resolved"])
        strict = bool(good and base and all(scores["resolved"][k] <= scores[base][k] for k in LIMITS))
        check(report, dict(baseline=base or "", passed=good, strict=strict,
                           wake_l2=scores["resolved"]["wake_l2"], transport_wake=scores["transport"]["wake_l2"],
                           transport_passed=ok(scores["transport"]), tail_passed=rows["resolved"]["tail_passed"],
                           tail_wake=float(rows["resolved"]["tail_wake_l2"])))
        flags = batch["masks"]
        ensure([int(r["frame"]) for r in flags] == list(range(count)), "Mask clock")
        widths = np.stack([column(flags, "lane"+str(j)) for j in range(4)], axis=1)
        ensure((widths > 0).all() and (widths <= 3*parent).all() and
               np.all(column(flags, "parent") == parent), "Mask bounds")
        pred = batch["forecast"]
        ensure([int(r["frame"]) for r in pred] == list(range(81, count+1)), "Forecast clock")
        for suffix, key in (("", "energy"), ("_fine", "fine_energy")):
            for m in ("hold", "linear", "temporal", "transport"):
                k = m+suffix
                close(report[k], np.sqrt(column(pred, k).sum()/column(pred, key).sum()))
        if arrays:
            np.testing.assert_array_equal(np.rint(tr.masks.sum(2)*parent/20), widths)
            with np.load(folder/f"{name}_predictions.npz", allow_pickle=False) as z:
                forecasts = z["wake"]
            ensure(checksum(forecasts) == info["prediction_sha256"], "Forecast hash")
            for r, actual in zip(pred, forecast_rows(name, observe(initial), tr.wake, forecasts, ref.wake)):
                check(r, actual)
        n = info["repeats"]
        times = batch.get("times", [])
        ensure(n == 0 or (not retro and p.profile == "rapid"), "Timing split")
        ensure(len(times) == n*(2 if parent == 20 else 3), "Timing rows")
        if not n:
            ensure(not any(report.get(k) for k in ("ratio", "from_rest", "strict_ratio")), "Untimed ratio")
            continue
        spin = float(times[0]["spin_s"])
        for j, order in enumerate(balanced(name, base, parent, n), 1):
            rr = [r for r in times if int(r["repeat"]) == j]
            ensure([r["method"] for r in rr] == order and
                   [int(r["position"]) for r in rr] == list(range(1, len(order)+1)), "Timing order")
        for r in times:
            close(r["spin_s"], spin)
            cost = sum(float(r[k]) for k in ("fit_s", "decision_s", "remap_s"))
            close(cost, r["control_s"])
            ensure(0 <= cost < float(r["total_s"]) and spin > 0, "Time bounds")
            ensure((float(r["fit_s"]) > 0) == (r["method"] in ("transport", "resolved")), "Fit clock")
        def samples(m, key="total_s"):
            return column([r for r in times if r["method"] == m], key)
        u, a = samples(base or "uniform30"), samples("resolved")
        b = samples("transport") if parent == 30 else a
        check(report, dict(uniform_s=median(u), resolved_s=median(a), transport_s=median(b),
                           spin_s=spin, fit_s=median(samples("resolved", "fit_s"))))
        if good and base:
            check(report, dict(ratio=median(u)/median(a), from_rest=(spin+median(u))/(spin+median(a)),
                               wins=sum(u > a)))
        else:
            ensure(not report.get("ratio") and not report.get("from_rest"), "Failed timing gate")
        if strict:
            close(report["strict_ratio"], median(u)/median(a))
        else:
            ensure(not report.get("strict_ratio"), "Strict ratio")
    print("Verified", folder, len(cases), "trajectories,", len(tables["samples"]), "scored samples,",
          len(tables.get("times", [])), "timings")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument("--arrays", action="store_true")
    parser.add_argument("--previous", type=Path)
    args = parser.parse_args()
    for root in args.folders:
        audit(root, args.arrays, args.previous)
