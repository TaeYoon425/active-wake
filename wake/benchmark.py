"""Reproduce the end-to-end CPU comparison. Install the benchmark extra for PyTorch."""
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import scipy

from .baselines import fit_fixed, predict_fixed
from .data import SHA256, load, prepare
from .flow_bench import benchmark_flows
from .phase import PhaseModel
from .simulate import save_rows

SEEDS = [17, 37, 73, 101, 137]


def measure(fn, repeat=7):
    """Measure an entire batch of decisions, including selection and reading."""
    result = fn()
    times = []
    for _ in range(repeat):
        start = perf_counter()
        fn()
        times.append(1e3*(perf_counter()-start))
    return result, float(np.median(times))


def errors(pred, target):
    return np.sqrt(np.mean((pred - target[:, None])**2, axis=0))


def stress(model, series, static, out, smoke):
    from .policy import Reader
    records = []
    for noise in (.05, .1, .2):
        data, _ = prepare(series, 6, 5, noise, 2001)
        m = model if noise == .1 else PhaseModel.fit(data["train"], noise)
        order = static if noise == .1 else m.fixed_order(2)
        for seed in range(2001, 2003 if smoke else 2031):
            test = prepare(series, 6, 5, noise, seed)[0]["test"]
            a, b = [m.sense(test.history, Reader(test.probes), 2, order=o) for o in (None, order)]
            records.append(dict(noise=noise, seed=seed, active=errors(a.pred, test.target)[2],
                                fixed=errors(b.pred, test.target)[2]))
    save_rows(out/"noise.csv", records)
    summary = []
    for noise in (.05, .1, .2):
        block = [row for row in records if row["noise"] == noise]
        summary.append(dict(noise=noise, n=len(block),
                            active=float(np.mean([r["active"] for r in block])),
                            fixed=float(np.mean([r["fixed"] for r in block])),
                            wins=sum(int(r["active"] < r["fixed"]) for r in block)))
    return summary


def benchmark_sensing(out, cache, smoke):
    import torch
    from .model import fit
    from .policy import choose_threshold, Reader, rollout

    torch.set_num_threads(1)
    seeds = SEEDS[:1] if smoke else SEEDS
    steps, members = (6, 2) if smoke else (400, 5)
    source = "synthetic" if smoke else "cylinder"
    series = load(source, cache)
    parts, stats = prepare(series, 6, 5, .1, seeds[0])
    train = parts["train"]
    start = perf_counter()
    phase = PhaseModel.fit(train, .1)
    phase_fit_s = perf_counter()-start
    static = phase.fixed_order(8)
    original, weights = fit_fixed(train, 8, .1)
    np.savez_compressed(out/"phase.npz", **asdict(phase), mean=stats["mean"], std=stats["std"],
                        layout=series.layout, reference=series.reference, lead=5)
    meta = dict(source=source, source_sha256=None if smoke else SHA256, phase_fit_s=phase_fit_s,
                period_frames=2*np.pi/phase.omega, profile_rmse=phase.fit_rmse, history=6,
                horizon=5, noise=.1, seeds=seeds, steps=steps, members=members, split=stats["bounds"],
                static_order=static, original_order=original, torch=str(torch.__version__),
                threshold_target=.04, trials=[])
    rows, logs, curves = [], [], []
    for seed in seeds:
        print(f"Wake: fitting legacy models and replaying seed {seed}", flush=True)
        data, _ = prepare(series, 6, 5, .1, seed)
        val, test = data["val"], data["test"]
        v = phase.sense(val.history, Reader(val.probes), 8)
        rule = choose_threshold(v, val.target, meta["threshold_target"])
        start = perf_counter()
        nets, _, _ = fit(train, 8, members, steps, seed, "cpu", .1)
        meta["trials"].append(dict(seed=seed, stopping=rule, legacy_fit_s=perf_counter()-start))
        h = test.history

        def legacy(name):
            return rollout(nets, h, Reader(test.probes), name, original, 2, .1, seed)

        def new(order=None, stop=None, budget=2):
            return phase.sense(h, Reader(test.probes), budget, order=order, stop=stop)

        recipes = {
            "legacy_fixed": lambda: legacy("fixed"),
            "legacy_goal": lambda: legacy("goal"),
            "phase_original": lambda: new(original),
            "phase_static": lambda: new(static),
            "phase_active": lambda: new(),
            "phase_stop": lambda: new(stop=rule["threshold"], budget=8),
        }
        frozen = {key: measure(fn) for key, fn in recipes.items()}
        ridge, ridge_time = measure(lambda: predict_fixed(h, Reader(test.probes),
                                                          original[:2], weights[:3]))
        full = {key: new(order, budget=8) for key, order in
                (("phase_original", original), ("phase_static", static), ("phase_active", None))}
        for name, tr in full.items():
            if not np.array_equal(tr.actions[:, :2], frozen[name][0].actions):
                raise RuntimeError("Prefix actions depend on budget")
        # All decisions have now been made. Targets are used below for scoring only.
        for name, tr in full.items():
            for k, score in enumerate(errors(tr.pred, test.target)):
                curves.append(dict(seed=seed, method=name, budget=k, nrmse=float(score)))
        for name in [*recipes, "ridge"]:
            if name == "ridge":
                pred, ms = ridge[:, 2], ridge_time
                actions = np.tile(original[:2], (len(h), 1))
                counts = np.full(len(h), 2)
            else:
                tr, ms = frozen[name]
                pred, actions, counts = tr.at_stop(), tr.actions, tr.count
            score = np.sqrt(np.mean((pred-test.target)**2))
            rows.append(dict(seed=seed, method=name, extra=counts.mean(), nrmse=score,
                             rmse=score*stats["std"][-1], batch_ms=ms, windows=len(h)))
            for i, frame in enumerate(test.anchor):
                logs.append(dict(seed=seed, method=name, frame=frame, lead=5,
                                 extra=counts[i], actual_z=test.target[i].item(), predicted_z=pred[i],
                                 actions=" ".join(map(str, actions[i, :counts[i]]))))
    summary = []
    for method in dict.fromkeys(r["method"] for r in rows):
        subset = [r for r in rows if r["method"] == method]
        values = np.array([r["nrmse"] for r in subset])
        summary.append(dict(method=method, seeds=len(subset), nrmse=values.mean(),
                            nrmse_sd=values.std(ddof=1) if len(subset)>1 else "",
                            mean_extra=np.mean([r["extra"] for r in subset]),
                            median_batch_ms=np.median([r["batch_ms"] for r in subset])))
    meta["noise_test"] = stress(phase, series, static, out, smoke)
    for name, entries in (("sensing", rows), ("summary", summary), ("observations", logs),
                          ("budget", curves)):
        save_rows(out/f"{name}.csv", entries)
    return meta, summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cache", type=Path, default=Path("data"))
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--smoke", action="store_true", help="Short synthetic installation test only")
    args = p.parse_args(argv)
    if args.out.exists() or args.repeats < 1:
        p.error("Use a new --out directory and --repeats >= 1")
    args.out.mkdir(parents=True)
    start = perf_counter()
    from .figures import overview
    program = Path(__file__).parent
    meta = dict(version="0.2.0", smoke=args.smoke, python=platform.python_version(),
                os=platform.system(), architecture=platform.machine(), numpy=np.__version__,
                scipy=scipy.__version__, threads={k:os.getenv(k) for k in
                ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")},
                files={file.name:sha256(file.read_bytes()).hexdigest()
                       for file in sorted(program.glob("*.py"))})
    meta["wake"], wake = benchmark_sensing(args.out, args.cache, args.smoke)
    meta["flow"], flows, history = benchmark_flows(args.out, args.repeats, args.smoke)
    overview(args.out, meta, wake, flows, history)
    meta["elapsed_s"] = perf_counter()-start
    (args.out/"manifest.json").write_text(json.dumps(meta, indent=2, allow_nan=False)+"\n")
    print(f"Benchmark saved to {args.out} in {meta['elapsed_s']:.1f} s", flush=True)


if __name__ == "__main__":
    main()
