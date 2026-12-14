"""Controlled comparison using paired runs in shuffled order and a finer reference."""
from dataclasses import asdict
from time import perf_counter
import numpy as np

from .simulate import CASES, save_rows
from .solver import Focus, compare, initial_condition, integrate, norms

SIZES = (48, 64, 80, 84, 90, 96, 108, 112, 128, 160, 180, 192)
LIMITS = (1e-3, 5e-3)  # peak relative L2 error on velocity and vorticity


def benchmark_flows(out, repeats, smoke=False):
    dt, steps, save, fine = (.01, 12, 4, 80) if smoke else (.0125, 320, 8, 256)
    sizes = (32, 48, 64) if smoke else SIZES
    focus = Focus(sizes, 2) if smoke else Focus()
    rng = np.random.default_rng(452)
    summaries, history, timing, errors = [], [], [], []
    setup = dict(dt=dt, steps=steps, save_every=save, reference_n=fine,
                 reference_dt=dt/2, focus=asdict(focus), repeats=repeats,
                 limits=LIMITS, seed=7321, fixed_sides=sizes, cases={})
    for case in (("taylor",) if smoke else ("merger", "decay", "shear")):
        print(f"Flow {case}: computing {fine}² reference", flush=True)
        initial = initial_condition(case, fine, seed=setup["seed"])
        nu = CASES[case]
        start = perf_counter()
        ref = integrate(initial, dt=dt/2, n=fine, steps=steps*2, viscosity=nu, save_every=save*2)
        setup["cases"][case] = dict(viscosity=nu, reference_s=perf_counter()-start)
        variants = {str(n): dict(n=n) for n in sizes}
        variants["adaptive"] = dict(focus=focus)
        for opts in variants.values():
            integrate(initial, dt=dt, steps=3, viscosity=nu, **opts)
        times = {name: [] for name in variants}
        results = {}
        for r in range(repeats):
            for key in rng.permutation(list(variants)).tolist():
                start = perf_counter()
                sol = integrate(initial, dt=dt, steps=steps, viscosity=nu, save_every=save,
                                **variants[key])
                elapsed = perf_counter()-start
                times[key].append(elapsed)
                timing.append(dict(case=case, variant=key, repeat=r+1, seconds=elapsed))
                if r == 0:
                    err = compare(sol, ref)
                    for t, (u, w) in zip(sol.times, err):
                        errors.append(dict(case=case, variant=key, time=t, velocity=u, vorticity=w))
                    u, w = err.max(axis=0)
                    ok = bool(u <= LIMITS[0] and w <= LIMITS[1])
                    results[key] = dict(case=case, variant=key, velocity=float(u), vorticity=float(w),
                                        passed=int(ok), stage_points=sol.work, max_cfl=sol.max_cfl,
                                        energy_ratio=float((norms(sol.spectra[-1])[0] /
                                                            norms(sol.spectra[0])[0])**2))
                    if key == "adaptive":
                        history.extend(dict(case=case, step=i, time=i*dt, side=n)
                                       for i, n in enumerate(sol.sizes))
                        np.savez_compressed(out/f"{case}.npz", sizes=sol.sizes, times=sol.times,
                                            **{f"w{i}": s for i, s in enumerate(sol.spectra)})
                del sol
            print(f"Flow {case}: repetition {r+1}/{repeats}", flush=True)
        for key, values in times.items():
            results[key]["median_s"] = float(np.median(values))
            summaries.append(results[key])
        eligible = [v for k, v in results.items() if k != "adaptive" and v["passed"]]
        adaptive = results["adaptive"]
        if eligible and adaptive["passed"]:
            fastest = min(eligible, key=lambda v:v["median_s"])
            setup["cases"][case].update(fastest_fixed=int(fastest["variant"]),
                speedup=fastest["median_s"]/adaptive["median_s"],
                stage_point_reduction=1-adaptive["stage_points"]/fastest["stage_points"])
        else:
            setup["cases"][case].update(fastest_fixed=None, speedup=None, stage_point_reduction=None)
    for name, rows in (("flow", summaries), ("resolution", history), ("times", timing),
                       ("errors", errors)):
        save_rows(out/f"{name}.csv", rows)
    return setup, summaries, history
