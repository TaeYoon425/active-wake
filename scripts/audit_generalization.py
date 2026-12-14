"""Validate inputs, trajectories, forecasts, sample clocks and paired ratios."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from wake.cylinder_bench import digest
from wake.driven import observe
from wake.generalize import (METHODS, SEED, SOURCES, UNIFORM, forecast_rows, frames,
                             round_order)
from wake.inlets import LONG, SUITE, length
from wake.regimes import LIMITS, Trace
from wake.study import checksum
from wake.sweep import fingerprint


def ensure(condition, message):
    if not condition:
        raise ValueError(message)


def close(x, y):
    np.testing.assert_allclose(float(x), float(y), rtol=1e-9, atol=1e-12)


def check(row, recovered):
    for k, v in recovered.items():
        if isinstance(v, (str, bool, np.bool_)):
            ensure(str(v) == row[k], f"{k} mismatch")
        else:
            close(row[k], v)


def column(rows, key):
    return np.array([float(r[key]) for r in rows])


def metrics(rows):
    def rms(key):
        return np.mean((column(rows, key)-column(rows, "ref_"+key))**2)**.5
    return dict(wake_l2=np.sqrt(column(rows, "squared_error").sum()/column(rows, "squared_reference").sum()),
                drag_relative=abs(column(rows, "drag").mean()/column(rows, "ref_drag").mean()-1),
                lift_rmse=rms("lift"), probe_rmse=rms("probe"))


def ok(e):
    return all(0 <= e[k] <= limit for k, limit in LIMITS.items())


def check_timing(rows, report, case, repeats, scores, base, shared, strict):
    grid = base or "uniform30"
    order = (grid, "world", "transport")
    for i, methods in enumerate(round_order(case, order, repeats), 1):
        batch = [r for r in rows if int(r["repeat"]) == i]
        ensure([r["method"] for r in batch] == methods, "Round order")
        ensure([int(r["position"]) for r in batch] == [1, 2, 3], "Round position")
    spin = float(rows[0]["spin_s"])
    for r in rows:
        m = r["method"]
        ensure(r["trace_sha256"] == scores[m]["trace_sha256"], "Timed trajectory changed")
        close(r["spin_s"], spin)
        costs = [float(r[k]) for k in ("fit_s", "decision_s", "remap_s")]
        close(r["control_s"], sum(costs))
        ensure(spin > 0 and min(costs) >= 0 and float(r["total_s"]) > sum(costs), "Invalid timer")
        ensure((costs[0] > 0) == (m in ("world", "transport")), "Training clock")
    def values(m, key="total_s"):
        return column([r for r in rows if r["method"] == m], key)
    u, w, t = map(values, order)
    a, b = median(u), median(t)
    check(report, dict(timed_grid=grid, uniform_s=a, world_s=median(w), transport_s=b,
                       spin_s=spin, fit_s=median(values("transport", "fit_s")),
                       control_s=median(values("transport", "control_s")),
                       previous_control_s=median(values("world", "control_s"))))
    if shared:
        check(report, dict(ratio=a/b, from_rest=(spin+a)/(spin+b), paired_min=min(u/t),
                           paired_max=max(u/t), wins=sum(u > t)))
    else:
        ensure(not any(report.get(k) for k in ("ratio", "from_rest", "paired_min", "paired_max", "wins")),
               "Failed comparison has a ratio")
    if strict:
        close(report["strict_ratio"], a/b)
    else:
        ensure(not report.get("strict_ratio"), "Unqualified strict ratio")


def audit(folder, arrays=False):
    meta = json.loads((folder/"manifest.json").read_text())
    ensure(meta["source"] == {n: digest(ROOT/"wake"/n) for n in SOURCES}, "Source changed")
    ensure(meta["limits"] == LIMITS and meta["seed"] == SEED and
           meta["reference_d"] == 60 and meta["discard"] == 80, "Protocol changed")
    cases = meta["cases"]
    repeats = meta["repeats"]
    ensure(cases and repeats >= 0 and (not repeats or meta["workers"] == 1), "Run configuration")
    tables = {}
    names = ["summary", "scores", "samples", "forecast", "masks"] + (["times"] if repeats else [])
    ensure(sorted(meta["results"]) == sorted(n+".csv" for n in names), "Missing table")
    for n in names:
        p = folder/(n+".csv")
        ensure(digest(p) == meta["results"][p.name], "Changed "+p.name)
        with p.open() as f:
            tables[n] = list(csv.DictReader(f))
        ensure({r["case"] for r in tables[n]} == set(cases), "Wrong case list")
    for case, details in cases.items():
        count = length(case)
        inlet = SUITE[case]
        ensure(details["frames"] == count and all(details[k] == v for k, v in vars(inlet).items())
               and details["drive_sha256"] == checksum(inlet.trace(116., 60, count)), "Inlet definition")
        sub = {k: [r for r in rows if r["case"] == case] for k, rows in tables.items()}
        expected = dict(summary=1, scores=len(METHODS), samples=(count-80)*len(METHODS),
                        forecast=count-80, masks=4*count, times=3*repeats)
        for k in sub:
            ensure(len(sub[k]) == expected[k], "Row count for "+k)
        report, = sub["summary"]
        check(report, dict(**vars(inlet), frames=count))
        scores = {r["method"]: r for r in sub["scores"]}
        ensure(set(scores) == set(METHODS), "Solver list")
        def get(key, method):
            return [r for r in sub[key] if r["method"] == method]
        if arrays:
            ref = Trace.load(folder/f"{case}_reference.npz")
            initial = np.load(folder/f"{case}_initial.npy", allow_pickle=False)
            ensure(fingerprint(ref) == details["reference_sha256"] and
                   checksum(initial) == details["initial_sha256"], "Restart or fine reference")
        ref_data = None
        measured = {}
        for method, row in scores.items():
            sample = get("samples", method)
            ensure([int(r["frame"]) for r in sample] == list(range(81, count+1)), "Clock")
            signature = np.stack([column(sample, k) for k in
                                  ("squared_reference", "ref_drag", "ref_lift", "ref_probe")])
            if ref_data is None:
                ref_data = signature
            np.testing.assert_array_equal(signature, ref_data)
            full = metrics(sample)
            end = metrics(sample[-120 if case in LONG else -60:])
            measured[method] = full
            check(row, dict(**full, passed=ok(full), tail_passed=ok(end),
                            **{"tail_"+k: v for k, v in end.items()}))
            if method not in UNIFORM:
                saved = get("masks", method)
                ensure([int(r["frame"]) for r in saved] == list(range(count)), "Mask clock")
                bits = [r["mask"] for r in saved]
                if method == "world":
                    ensure(all(len(b) == 72 and set(b) <= {"1", "0"} and 16 <= b.count("1") <= 36
                               for b in bits), "Invalid tile mask")
                else:
                    ensure(all(len(b) == 240 and set(b) <= {"1", "0"} and
                               all(b[i] == "1" and "01" not in b[i:i+60] for i in range(0,240,60))
                               for b in bits), "Invalid front")
                    close(row["checks"], 1 if method == "fixed" else count//5)
                area = 100 if method == "world" else 10
                close(row["mean_extra_cells"], area*np.mean([b.count("1") for b in bits]))
                close(row["changes"], sum(a != b for a, b in zip(bits, bits[1:])))
                ensure(int(row["changes"]) < int(row["checks"]) <= count, "Mesh check count")
            if arrays:
                tr = Trace.load(folder/f"{case}_{method}.npz")
                ensure(fingerprint(tr) == row["trace_sha256"], "Numerical trajectory")
                if method not in UNIFORM:
                    ensure(bits == ["".join(map(str, m.astype(int).flat)) for m in tr.masks], "Stored masks")
                for r, regenerated in zip(sample, frames(case, method, tr, ref)):
                    check(r, regenerated)
                if method == "transport":
                    guided = tr.wake
        base = next((m for m in UNIFORM if ok(measured[m])), None)
        def strict(m):
            return bool(base and ok(measured[m]) and
                        all(measured[m][k] <= measured[base][k] for k in LIMITS))
        check(report, dict(baseline=base or "", uniform30_wake=measured["uniform30"]["wake_l2"],
                           old_wake=measured["world"]["wake_l2"], fixed_wake=measured["fixed"]["wake_l2"],
                           current_wake=measured["current"]["wake_l2"],
                           wake_l2=measured["transport"]["wake_l2"], old_passed=ok(measured["world"]),
                           passed=ok(measured["transport"]), old_strict=strict("world"), strict=strict("transport"),
                           tail_wake=float(scores["transport"]["tail_wake_l2"]),
                           tail_passed=scores["transport"]["tail_passed"]))
        if base:
            close(report["uniform_wake"], measured[base]["wake_l2"])
        pred = sub["forecast"]
        ensure([int(r["frame"]) for r in pred] == list(range(81, count+1)), "Forecast alignment")
        for suffix, key in (("", "energy"), ("_fine", "fine_energy")):
            for m in ("hold", "linear", "temporal", "transport"):
                k = m+suffix
                close(report[k], np.sqrt(column(pred, k).sum()/column(pred, key).sum()))
        if arrays:
            with np.load(folder/f"{case}_predictions.npz", allow_pickle=False) as z:
                guesses = z["wake"]
            ensure(checksum(guesses) == details["prediction_sha256"], "Forecast hash")
            replay = forecast_rows(case, observe(initial), guided, guesses, ref.wake)
            for r, rebuilt in zip(pred, replay):
                check(r, rebuilt)
        if repeats:
            check_timing(sub["times"], report, case, repeats, scores, base,
                         bool(base and ok(measured["transport"])), strict("transport"))
        else:
            ensure(not report.get("ratio") and not report.get("strict_ratio"), "Untimed ratio")
    print("Verified", folder, len(cases), "inlets,", len(tables["samples"]), "scored samples,",
          len(tables["forecast"]), "forecasts,", len(tables.get("times", [])), "timings")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folders", type=Path, nargs="+")
    p.add_argument("--arrays", action="store_true")
    args = p.parse_args()
    for folder in args.folders:
        audit(folder, args.arrays)
