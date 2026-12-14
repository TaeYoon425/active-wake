"""Check each reported error and cost. Optionally replay every saved weight on CPU."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean
import sys
from types import SimpleNamespace


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def check(ok, what):
    if not ok:
        raise ValueError(what)


def verify_rows(root, cfg, trials):
    rows = read(root / "predictions.csv")
    stats = read(root / "test.csv")
    summary = read(root / "summary.csv")
    groups = {}
    for r in rows:
        key = int(r["seed"]), r["method"], r["budget"]
        actions = [int(i) for i in r["actions"].split()]
        check(int(r["target_frame"]) - int(r["frame"]) == cfg.horizon, "Bad lead")
        check(len(set(actions)) == len(actions) == int(r["extra"]), "Duplicate or missing action")
        check(all(0 <= i < 24 for i in actions), "Bad action")
        check(len(actions) <= cfg.budget, "Exceeded measurement budget")
        check(r["budget"] == "stop" or int(r["budget"]) == len(actions), "Incorrect cost")
        groups.setdefault(key, []).append(r)
    check(len(groups) == len(stats) == len(cfg.seeds)*(5*(cfg.budget+1)+2), "Missing groups")
    for item in stats:
        seed = int(item["seed"])
        key = seed, item["method"], item["budget"]
        block = groups[key]
        meta = trials[seed]
        frames = list(range(meta["stats"]["bounds"][2]+cfg.history,
                            meta["stats"]["bounds"][3]-cfg.horizon))
        check([int(r["frame"]) for r in block] == frames, f"Unexpected test frames {key}")
        rmse = math.sqrt(mean((float(r["actual"])-float(r["predicted"]))**2 for r in block))
        nrmse = rmse / meta["stats"]["std"][-1]
        total = cfg.history + mean(int(r["extra"]) for r in block)
        for field, value in (("rmse", rmse), ("nrmse", nrmse), ("total", total)):
            check(math.isclose(float(item[field]), value, abs_tol=1e-7), f"{key}: {field}")
    check(len(summary) == 5*(cfg.budget+1)+2, "Missing summary rows")
    for item in summary:
        subset = [r for r in stats if (r["method"],r["budget"]) == (item["method"],item["budget"])]
        check(len(subset) == len(cfg.seeds), "Missing seed")
        for key in ("nrmse", "total", "extra", "mae", "rmse"):
            check(math.isclose(float(item[key]), mean(float(r[key]) for r in subset), abs_tol=1e-8),
                  f"Incorrect mean {key}")
    print(f"Verified {len(rows)} forecasts, {len(stats)} per-seed rows and {len(summary)} means.")
    return groups


def replay(root, cache, cfg, groups):
    import numpy as np
    import torch
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from wake.data import load, prepare
    from wake.model import World, HistoryGRU
    from wake.experiment import predict, score

    torch.set_num_threads(1)
    series = load(cfg.source, cache)
    for seed in cfg.seeds:
        saved = torch.load(root / f"model-{seed}.pt", map_location="cpu", weights_only=True)
        data, stats = prepare(series, cfg.history, cfg.horizon, cfg.noise, seed)
        test = data["test"]
        meta = saved["meta"]
        np.testing.assert_allclose(stats["std"], meta["stats"]["std"])
        np.testing.assert_allclose(series.layout, saved["layout"].numpy())
        nets = []
        for state in saved["worlds"]:
            net = World(len(series.layout))
            net.load_state_dict(state)
            nets.append(net.eval())
        gru = HistoryGRU()
        gru.load_state_dict(saved["gru"])
        paths = predict(nets, gru.eval(), test.history, test.probes, meta["order"],
                        [w.numpy() for w in saved["ridge"]], cfg, seed, meta["stopping"]["threshold"])
        _, rows = score(test, paths, stats["std"][-1], stats["mean"][-1], cfg, seed, True)
        for r in rows:
            old = groups[seed, r["method"], str(r["budget"])][r["frame"]-test.anchor[0]]
            check(old["actions"] == r["actions"], f"Action mismatch for seed {seed}")
            for col in ("predicted", "actual"):
                check(math.isclose(float(old[col]), r[col], abs_tol=1e-5), f"{col} mismatch, seed {seed}")
        print(f"Replayed seed {seed} with identical actions.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", type=Path)
    p.add_argument("--replay", action="store_true")
    p.add_argument("--cache", type=Path, default=Path("data"))
    a = p.parse_args()
    meta = json.loads((a.results / "manifest.json").read_text())
    cfg = SimpleNamespace(**meta["config"])
    groups = verify_rows(a.results, cfg, {r["seed"]:r for r in meta["trials"]})
    if a.replay:
        replay(a.results, a.cache, cfg, groups)


if __name__ == "__main__":
    main()
