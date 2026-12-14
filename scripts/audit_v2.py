"""Audit reported errors, budgets, time ratios and the fitted active predictor."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def rows(base, name):
    with (base / (name+".csv")).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def close(a, b):
    np.testing.assert_allclose(float(a), float(b), rtol=1e-7, atol=1e-10)


def audit_sensing(base, info, replay, cache):
    logs = rows(base, "observations")
    scores = rows(base, "sensing")
    summary = rows(base, "summary")
    seeds = info["seeds"]
    check(len(scores) == len(seeds)*7 and len(summary) == 7, "Incorrect method counts")
    lower, upper = info["split"][-2:]
    anchors = np.arange(lower+info["history"], upper-info["horizon"])
    check(len(logs) == len(scores)*len(anchors), "Missing observations")
    for entry in summary:
        method = entry["method"]
        subset = [r for r in scores if r["method"] == method]
        check([int(r["seed"]) for r in subset] == seeds, "Incomplete seed set")
        for item in subset:
            samples = [r for r in logs if r["method"] == method and r["seed"] == item["seed"]]
            np.testing.assert_array_equal([int(r["frame"]) for r in samples], anchors)
            for sample in samples:
                selected = [int(i) for i in sample["actions"].split()]
                check(len(set(selected)) == len(selected) == int(sample["extra"]), "Invalid query count")
                check(all(0 <= i < 24 for i in selected), "Bad action index")
                check(len(selected) <= 8 if method=="phase_stop" else len(selected)==2, "Budget")
            err = [float(r["actual_z"])-float(r["predicted_z"]) for r in samples]
            close(np.sqrt(np.mean(np.square(err))), item["nrmse"])
            close(np.mean([int(r["extra"]) for r in samples]), item["extra"])
        close(np.mean([float(r["nrmse"]) for r in subset]), entry["nrmse"])
        close(np.median([float(r["batch_ms"]) for r in subset]), entry["median_batch_ms"])
    print(f"Verified {len(logs)} prediction records and {len(scores)} per-seed scores.")
    if replay:
        from wake.phase import WakePredictor
        from wake.data import load, prepare
        predictor = WakePredictor.load(base/"phase.npz")
        series = load(info["source"], cache)
        for seed in seeds:
            test = prepare(series, info["history"], info["horizon"], info["noise"], seed)[0]["test"]
            avg, sd = predictor.mean, predictor.std
            h = test.history*sd[0]+avg[0]
            raw = test.probes*sd[1:-1]+avg[1:-1]
            tr = predictor.predict(h, lambda i, j: raw[i, j], 2)
            samples = [r for r in logs if r["method"]=="phase_active" and int(r["seed"])==seed]
            actions = [[int(j) for j in r["actions"].split()] for r in samples]
            np.testing.assert_array_equal(tr.actions, actions)
            np.testing.assert_allclose((tr.at_stop()-avg[-1])/sd[-1],
                                       [float(r["predicted_z"]) for r in samples], atol=1e-7)
            np.testing.assert_allclose(test.target, [float(r["actual_z"]) for r in samples])
        print(f"Replayed the saved active model for {len(seeds)} seed(s).")


def audit_flow(base, info):
    errors, times = rows(base, "errors"), rows(base, "times")
    flows, levels = rows(base, "flow"), rows(base, "resolution")
    for name, case in info["cases"].items():
        eligible = []
        active = None
        entries = [r for r in flows if r["case"] == name]
        expected = {"adaptive", *[str(n) for n in info["fixed_sides"]]}
        check({r["variant"] for r in entries} == expected, "Missing benchmark")
        for entry in entries:
            grid = entry["variant"]
            err = [r for r in errors if r["case"]==name and r["variant"]==grid]
            np.testing.assert_allclose([float(r["time"]) for r in err],
                np.arange(0, info["steps"]+1, info["save_every"])*info["dt"])
            values = [float(r["seconds"]) for r in times if r["case"]==name and r["variant"]==grid]
            check(len(values) == info["repeats"] and min(values) > 0, "Bad timing data")
            close(np.median(values), entry["median_s"])
            peaks = [max(float(r[k]) for r in err) for k in ("velocity", "vorticity")]
            close(peaks[0], entry["velocity"])
            close(peaks[1], entry["vorticity"])
            passed = all(value <= lim for value, lim in zip(peaks, info["limits"]))
            check(int(entry["passed"]) == int(passed), "Bad error gate")
            if grid == "adaptive":
                sizes = [int(r["side"]) for r in levels if r["case"]==name]
                check(len(sizes)==info["steps"], "Missing grid history")
                close(3*sum(n*n for n in sizes), entry["stage_points"])
                if passed:
                    active = entry
            elif passed:
                eligible.append(entry)
        if eligible and active:
            fastest = min(eligible, key=lambda r: float(r["median_s"]))
            close(fastest["variant"], case["fastest_fixed"])
            close(float(fastest["median_s"])/float(active["median_s"]), case["speedup"])
            close(1-int(active["stage_points"])/int(fastest["stage_points"]), case["stage_point_reduction"])
        else:
            check(case["speedup"] is None, "Unqualified speedup")
    print(f"Verified {len(times)} timings and {len(errors)} error samples.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", type=Path)
    p.add_argument("--cache", type=Path, default=Path("data"))
    p.add_argument("--replay", action="store_true")
    a = p.parse_args()
    info = json.loads((a.results/"manifest.json").read_text())
    for name, digest in info["files"].items():
        check(Path(name).name==name and name.endswith(".py"), "Wrong module path")
        check(sha256((ROOT/"wake"/name).read_bytes()).hexdigest()==digest, f"Source changed: {name}")
    audit_sensing(a.results, info["wake"], a.replay, a.cache)
    audit_flow(a.results, info["flow"])


if __name__ == "__main__":
    main()
