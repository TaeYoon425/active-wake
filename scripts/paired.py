"""Follow-up timing against fixed sizes frozen after the first Colab grid sweep."""
import argparse
import json
from pathlib import Path
import platform
import sys
from time import perf_counter

import numpy as np
import scipy

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wake.flow_bench import LIMITS
from wake.simulate import CASES, save_rows
from wake.solver import Focus, compare, initial_condition, integrate


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cache", type=Path, help=argparse.SUPPRESS)
    p.add_argument("--pairs", type=int, default=10)
    p.add_argument("--fixed", nargs=3, type=int, default=[84,128,180])
    a = p.parse_args()
    if a.out.exists() or a.pairs < 2 or a.pairs % 2:
        p.error("Specify a new output directory and a positive even number of pairs.")
    a.out.mkdir(parents=True)
    details, summary = [], []
    for case, n in zip(("merger","decay","shear"), a.fixed):
        print(f"Pairing {case} with fixed {n}²", flush=True)
        w = initial_condition(case, 256, seed=7321)
        ref = integrate(w, n=256, dt=.00625, steps=640, viscosity=CASES[case], save_every=16)
        modes = {"adaptive":dict(focus=Focus()), "fixed":dict(n=n)}
        opts = dict(dt=.0125, steps=320, viscosity=CASES[case], save_every=8)
        # Untimed warm-up and independent accuracy check of each comparator.
        for mode in modes.values():
            sol = integrate(w, **opts, **mode)
            if np.any(compare(sol, ref).max(0) > LIMITS):
                raise RuntimeError(f"{case}: accuracy check failed, no qualified speedup")
            del sol
        ratios = []
        for i in range(a.pairs):
            order = ["adaptive","fixed"] if i % 2 else ["fixed","adaptive"]
            times = {}
            for tag in order:
                start = perf_counter()
                sol = integrate(w, **opts, **modes[tag])
                times[tag] = perf_counter()-start
                del sol
            ratios.append(times["fixed"]/times["adaptive"])
            details.append(dict(case=case, side=n, pair=i+1, first=order[0],
                                adaptive_s=times["adaptive"], fixed_s=times["fixed"],
                                speedup=ratios[-1]))
        q1, med, q3 = np.quantile(ratios, [.25,.5,.75])
        summary.append(dict(case=case, side=n, pairs=a.pairs, wins=int(np.sum(np.array(ratios)>1)),
                            q25=q1, median=med, q75=q3))
        print(summary[-1], flush=True)
    save_rows(a.out/"pairs.csv", details)
    save_rows(a.out/"paired_summary.csv", summary)
    meta = dict(os=platform.system(), architecture=platform.machine(), python=platform.python_version(),
                numpy=np.__version__, scipy=scipy.__version__, pairs=a.pairs, fixed=a.fixed)
    (a.out/"system.json").write_text(json.dumps(meta, indent=2)+"\n")


if __name__ == "__main__":
    main()
