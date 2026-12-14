"""Run one physical flow. An initial field is a real, zero-mean periodic .npy array."""
import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .solver import Focus, initial_condition, integrate, norms, project

CASES = {"merger": .016, "decay": .016, "shear": .001, "taylor": .016}


def save_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def render(solution, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.fft import irfft2

    fig, axs = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    for ax, idx in zip(axs, [0, len(solution.times)//2, -1]):
        w = irfft2(solution.spectra[idx], norm="forward")
        limit = max(np.abs(w).max(), 1e-15)
        im = ax.imshow(w, cmap="RdBu_r", origin="lower", extent=(0, 2*np.pi, 0, 2*np.pi),
                       vmin=-limit, vmax=limit)
        ax.set(title=f"t = {solution.times[idx]:g}   |   {len(w)} × {len(w)}", xlabel="x", ylabel="y")
        fig.colorbar(im, ax=ax, shrink=.7)
    fig.suptitle("Vorticity   /   periodic domain   /   separate color scales", weight="bold")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--case", choices=CASES)
    source.add_argument("--initial", type=Path)
    parser.add_argument("--fixed", type=int, help="Side length for the fixed-grid comparator")
    parser.add_argument("--levels", nargs="+", type=int, default=list(Focus.levels))
    parser.add_argument("--tail", type=float, default=Focus.tail)
    parser.add_argument("--every", type=int, default=Focus.every)
    parser.add_argument("--viscosity", type=float)
    parser.add_argument("--dt", type=float, default=.0125)
    parser.add_argument("--steps", type=int, default=320)
    parser.add_argument("--save-every", type=int, default=8)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args(argv)
    if a.out.exists():
        parser.error("Use a new --out folder.")
    if a.initial is None and a.case is None:
        a.case = "merger"
    nu = CASES.get(a.case, .016) if a.viscosity is None else a.viscosity
    if a.initial is not None:
        initial = project(np.load(a.initial, allow_pickle=False))
    else:
        initial = initial_condition(a.case, seed=a.seed)
    focus = Focus(tuple(a.levels), a.every, a.tail) if a.fixed is None else None
    t0 = perf_counter()
    sol = integrate(initial, dt=a.dt, steps=a.steps, viscosity=nu, n=a.fixed,
                    focus=focus, save_every=a.save_every)
    elapsed = perf_counter()-t0
    a.out.mkdir(parents=True)
    u, v, w = sol.final
    np.savez_compressed(a.out / "final.npz", u=u, v=v, vorticity=w, t=sol.times[-1],
                        x=np.arange(len(u))*2*np.pi/len(u))
    np.savez_compressed(a.out / "spectra.npz", times=sol.times, sizes=sol.sizes,
                        **{f"w{i}": x for i, x in enumerate(sol.spectra)})
    rows = []
    for t, spec in zip(sol.times, sol.spectra):
        energy, enstrophy = .5*norms(spec)**2
        rows.append(dict(time=t, side=len(spec), kinetic_energy=energy, enstrophy=enstrophy))
    save_rows(a.out / "diagnostics.csv", rows)
    render(sol, a.out / "vorticity.png")
    meta = dict(case=a.case, seed=a.seed, viscosity=nu, grid=a.fixed,
                focus=asdict(focus) if focus else None, dt=a.dt, steps=a.steps,
                max_cfl=sol.max_cfl, stage_points=sol.work, seconds=elapsed)
    (a.out / "run.json").write_text(json.dumps(meta, indent=2, allow_nan=False)+"\n")
    print(f"{a.out}: {len(u)} × {len(u)}, {elapsed:.3f} s, max CFL {sol.max_cfl:.3f}")


if __name__ == "__main__":
    main()
