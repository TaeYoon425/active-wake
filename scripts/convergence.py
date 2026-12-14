"""Optional independent check with a second reference and smaller time step."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wake.simulate import CASES, save_rows
from wake.solver import Focus, compare, initial_condition, integrate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        p.error("Use a new --out filename.")
    rows = []
    for case in ("merger", "decay", "shear"):
        w = initial_condition(case, 256, seed=7321)
        common = dict(initial=w, viscosity=CASES[case])
        finer = integrate(**common, n=320, steps=1280, dt=.003125, save_every=32)
        reference = integrate(**common, n=256, steps=640, dt=.00625, save_every=16)
        adaptive = integrate(**common, focus=Focus(), steps=320, dt=.0125, save_every=8)
        for label, trial in (("reference", reference), ("adaptive", adaptive)):
            u, omega = compare(trial, finer).max(axis=0)
            row = dict(case=case, method=label, velocity=u, vorticity=omega)
            rows.append(row)
            print(row, flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_rows(args.out, rows)


if __name__ == "__main__":
    main()
