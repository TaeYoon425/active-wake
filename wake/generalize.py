"""Generalization experiment with separate accuracy and paired CPU timing modes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path
import random
from statistics import median
from time import perf_counter

import numpy as np

from .cylinder_bench import digest, environment, write_rows
from .driven import observe
from .guided import integrate, prepare_kernel
from .inlets import DEVELOPMENT, HELD, LONG, SUITE, TIMED, length
from .live import develop, rollout, warmup
from .online import NextWake
from .regimes import LIMITS, errors
from .standards import GRIDS, STANDARD_CODE, compute
from .study import ROOT, checksum
from .sweep import fingerprint, passed
from .transport import TransportWake

SOURCES = (*STANDARD_CODE, "transport.py", "guided.py", "generalize.py")
UNIFORM = GRIDS[:-1]
METHODS = (*UNIFORM, "world", "fixed", "current", "transport")
GROUPS = dict(development=tuple(DEVELOPMENT), held=tuple(HELD), stress=tuple(LONG), timed=TIMED)
SEED = 27182


def replay(initial, wake, model):
    """Post-process one trajectory. Every prediction precedes its observation."""
    model.update(initial)
    predictions = np.empty_like(wake)
    for i in range(len(wake)):
        predictions[i] = model.predict()
        if i+1 < len(wake):
            model.update(wake[i])
    return predictions


def forecast_rows(case, initial, wake, predicted, fine):
    """Compare two regressions on identical data, independent of grid decisions."""
    temporal = replay(initial, wake, NextWake())
    spatial = replay(initial, wake, TransportWake())
    if not np.array_equal(spatial, predicted):
        raise AssertionError("Controller prediction disagrees with prefix replay")
    for k in range(80, len(wake)):
        x, y, z = wake[k-1].astype(float), wake[k].astype(float), fine[k].astype(float)
        row = dict(case=case, frame=k+1, energy=float((y*y).sum()), fine_energy=float((z*z).sum()))
        for key, guess in (("hold", x), ("linear", 2*x-wake[k-2]),
                           ("temporal", temporal[k]), ("transport", spatial[k])):
            row[key] = float(((guess-y)**2).sum())
            row[key+"_fine"] = float(((guess-z)**2).sum())
        yield row


def skill(rows):
    result = {}
    for suffix, energy in (("", "energy"), ("_fine", "fine_energy")):
        norm = sum(r[energy] for r in rows)
        for key in ("hold", "linear", "temporal", "transport"):
            name = key+suffix
            result[name] = float(np.sqrt(sum(r[name] for r in rows)/norm))
    return result


def frames(case, method, trace, ref):
    for i in range(80, len(trace.wake)):
        x, y = trace.wake[i].astype(float), ref.wake[i].astype(float)
        yield dict(case=case, method=method, frame=i+1, squared_error=((x-y)**2).sum(),
                   squared_reference=(y*y).sum(), drag=trace.drag[i], ref_drag=ref.drag[i],
                   lift=trace.lift[i], ref_lift=ref.lift[i], probe=trace.probe[i], ref_probe=ref.probe[i])


def baseline(scores):
    return next((m for m in UNIFORM if scores[m]["passed"]), None)


def qualifies(row, base):
    return bool(base and row["passed"] and all(row[k] <= base[k] for k in LIMITS))


def round_order(name, methods, repeats):
    rng = random.Random(SEED + SUITE[name].seed)
    order = list(methods)
    for r in range(repeats):
        if r % len(order) == 0:
            rng.shuffle(order)
        yield order[:]
        order = order[1:]+order[:1]


def execute(start, method, count):
    if method in ("fixed", "current", "transport"):
        return integrate(start, frames=count, forecast=method == "transport", fixed=method == "fixed")
    return rollout(start, method, count)


def time_case(name, initial, hashes, prediction_hash, base, repeats):
    """Measure fresh rollouts in balanced, randomized order after warm-up."""
    start = develop(SUITE[name])
    if not np.array_equal(start.initial, initial):
        raise ArithmeticError("Different timed restart")
    spin = start.spin_s + start.collect_s
    methods = (base or "uniform30", "world", "transport")
    for method in methods:
        execute(start, method, 10)
    times = []
    for r, order in enumerate(round_order(name, methods, repeats), 1):
        for pos, method in enumerate(order, 1):
            begin = perf_counter()
            run = execute(start, method, length(name))
            total = perf_counter()-begin
            tr = run.trace
            if (fingerprint(tr) != hashes[method] or
                    (method == "transport" and checksum(run.predictions) != prediction_hash)):
                raise ArithmeticError("Different timed result")
            times.append(dict(case=name, repeat=r, position=pos, method=method, total_s=total,
                              fit_s=run.fit_s, decision_s=run.decision_s, remap_s=run.remap_s,
                              control_s=tr.control, spin_s=spin, trace_sha256=hashes[method]))
            print(name, method, r, round(total, 3), flush=True)
    return times


def timing_summary(times, base, passed_gate, strict):
    if not times:
        return {}
    comparator = base or "uniform30"
    def values(method, key):
        return [t[key] for t in times if t["method"] == method]
    u, w, t = (values(m, "total_s") for m in (comparator, "world", "transport"))
    a, b = median(u), median(t)
    spin = times[0]["spin_s"]
    row = dict(timed_grid=comparator, uniform_s=a, world_s=median(w), transport_s=b,
               spin_s=spin, fit_s=median(values("transport", "fit_s")),
               control_s=median(values("transport", "control_s")),
               previous_control_s=median(values("world", "control_s")))
    if base and passed_gate:
        ratios = [x/y for x, y in zip(u, t)]
        row.update(ratio=a/b, from_rest=(spin+a)/(spin+b), paired_min=min(ratios),
                   paired_max=max(ratios), wins=sum(r > 1 for r in ratios))
        if strict:
            row["strict_ratio"] = a/b
    return row


def evaluate(args):
    name, cache, out, arrays, repeats = args
    print("Preparing", name, flush=True)
    warmup()
    prepare_kernel()
    start, traces = compute(name, cache)
    count = length(name)
    ref = traces.pop("uniform60")
    if arrays:
        ref.save(out/f"{name}_reference.npz")
        np.save(out/f"{name}_initial.npy", start.initial)
    scores, sample, masks = {}, [], []
    for method in METHODS:
        run = None
        if method in UNIFORM:
            tr = traces[method]
        else:
            run = execute(start, method, count)
            tr = run.trace
            for i, m in enumerate(tr.masks):
                masks.append(dict(case=name, method=method, frame=i,
                                  mask="".join(map(str, m.astype(int).flat))))
        if arrays:
            tr.save(out/f"{name}_{method}.npz")
        metrics = errors(tr, ref)
        tail = errors(tr, ref, count-(120 if name in LONG else 60))
        scores[method] = dict(case=name, method=method, **metrics, passed=passed(metrics),
                              **{"tail_"+k: v for k, v in tail.items()}, tail_passed=passed(tail),
                              trace_sha256=fingerprint(tr), checks=run.checks if run else 0,
                              changes=run.changes if run else 0,
                              mean_extra_cells=(float(tr.masks.sum((1, 2)).mean()) *
                                                (100 if method == "world" else 10)) if run else 0.)
        sample.extend(frames(name, method, tr, ref))
        if method == "transport":
            prediction_hash = checksum(run.predictions)
            forecast = list(forecast_rows(name, observe(start.initial), tr.wake, run.predictions, ref.wake))
            if arrays:
                np.savez_compressed(out/f"{name}_predictions.npz", wake=run.predictions)
    base = baseline(scores)
    old, new = scores["world"], scores["transport"]
    strict = qualifies(new, scores.get(base))
    times = []
    if repeats:
        hashes = {k: s["trace_sha256"] for k, s in scores.items()}
        times = time_case(name, start.initial, hashes, prediction_hash, base, repeats)
    summary = dict(case=name, **asdict(start.case), frames=count, baseline=base or "",
                   uniform_wake=scores[base]["wake_l2"] if base else None,
                   uniform30_wake=scores["uniform30"]["wake_l2"],
                   old_wake=old["wake_l2"], fixed_wake=scores["fixed"]["wake_l2"],
                   current_wake=scores["current"]["wake_l2"],
                   wake_l2=new["wake_l2"], old_passed=old["passed"], passed=new["passed"],
                   old_strict=qualifies(old, scores.get(base)), strict=strict,
                   tail_wake=new["tail_wake_l2"], tail_passed=new["tail_passed"],
                   **skill(forecast), **timing_summary(times, base, new["passed"], strict))
    meta = dict(**asdict(start.case), frames=count, initial_sha256=checksum(start.initial),
                reference_sha256=fingerprint(ref), prediction_sha256=prediction_hash,
                drive_sha256=checksum(start.case.trace(116., 60, count)))
    print(name, f"wake {old['wake_l2']:.3%} -> {new['wake_l2']:.3%}",
          "pass", new["passed"], "strict", strict, flush=True)
    return meta, dict(summary=[summary], scores=list(scores.values()), samples=sample,
                      masks=masks, forecast=forecast, times=times)


def benchmark(out, cases, *, cache=None, arrays=False, repeats=0, workers=1):
    if (not cases or len(set(cases)) != len(cases) or not set(cases).issubset(SUITE)
            or workers < 1 or repeats < 0 or (repeats and workers != 1)):
        raise ValueError("Select distinct inlets and use only one worker for timings")
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    if any(out.iterdir()):
        raise FileExistsError("Choose a new output directory")
    manifest = dict(version="0.6.0", repeats=repeats, workers=workers, seed=SEED,
                    environment=environment(), limits=LIMITS, discard=80, reference_d=60,
                    source={k: digest(ROOT/k) for k in SOURCES}, cases={})
    jobs = [(name, cache, out, arrays, repeats) for name in cases]
    if workers == 1:
        results = list(map(evaluate, jobs))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(evaluate, jobs))
    for name, (info, _) in zip(cases, results):
        manifest["cases"][name] = info
    for key in results[0][1]:
        rows = [r for _, tables in results for r in tables[key]]
        if rows:
            write_rows(out/(key+".csv"), rows)
    manifest["results"] = {p.name: digest(p) for p in sorted(out.glob("*.csv"))}
    (out/"manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False)+"\n")
    return [tables["summary"][0] for _, tables in results]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--group", choices=GROUPS, default="held")
    group.add_argument("--cases", choices=SUITE, nargs="+")
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--arrays", action="store_true")
    parser.add_argument("--repeats", type=int, help="Paired timings. Defaults to 3 for the timed group, 0 otherwise")
    parser.add_argument("--workers", type=int, default=1)
    opts = vars(parser.parse_args())
    group = opts.pop("group")
    if not opts["cases"]:
        opts["cases"] = GROUPS[group]
    if opts["repeats"] is None:
        opts["repeats"] = 3 if group == "timed" else 0
    benchmark(**opts)


if __name__ == "__main__":
    main()
