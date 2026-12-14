"""Generate 0.6 figures and tables from verified results and sampled arrays."""
import argparse
import csv
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from wake.cylinder_bench import write_rows
from wake.inlets import FAMILIES, HELD, LEVELS, SUITE, TIMED, LONG
from wake.regimes import LIMITS

INK, BLUE, TEAL, RED = "#112B40", "#506A87", "#007B70", "#B04431"
PALE, GRID, DIM = "#F0F5F7", "#C6D6DE", "#41596B"
LABEL = dict(random="Random changes", rapid="Rapid changes", bursts="Irregular bursts")
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.titlecolor": INK,
                     "text.color": INK, "xtick.color": DIM, "ytick.color": DIM})


def load(folder, stem="summary"):
    with (folder/f"{stem}.csv").open() as f:
        return list(csv.DictReader(f))


def series(rows, key):
    return np.array([float(r[key]) for r in rows])


def summary(held, scores):
    by_key = {(r["case"], r["method"]): r for r in scores}
    for key in ("all", *FAMILIES, *LEVELS):
        rows = [r for r in held if key in ("all", r["profile"], int(r["reynolds"]))]
        now = series(rows, "wake_l2")
        for method in ("world", "fixed", "current", "transport", "uniform30", "uniform40", "baseline"):
            values = [by_key[r["case"], r["baseline"] if method == "baseline" else method]
                      for r in rows if method != "baseline" or r["baseline"]]
            wake = series(values, "wake_l2")
            if not len(wake):
                continue
            strict = 0
            for v in values:
                row = next(r for r in rows if r["case"] == v["case"])
                if row["baseline"] and v["passed"] == "True" and all(
                        float(v[k]) <= float(by_key[v["case"], row["baseline"]][k]) for k in LIMITS):
                    strict += 1
            result = dict(group=key, method=method, count=len(values),
                          passed=sum(v["passed"] == "True" for v in values),
                          strict=strict, tail_passed=sum(v["tail_passed"] == "True" for v in values),
                          wake_median=np.median(wake), wake_p90=np.quantile(wake, .9),
                          wake_max=max(wake), drag_median=np.median(series(values, "drag_relative")),
                          lift_median=np.median(series(values, "lift_rmse")),
                          probe_median=np.median(series(values, "probe_rmse")),
                          extra_cells_median=np.median(series(values, "mean_extra_cells")))
            if len(now) == len(wake):
                result.update(transport_lower=int(sum(now < wake)),
                              median_change=np.median(now-wake))
            yield result


def matrix(rows, output):
    fig, axes = plt.subplots(1, 3, figsize=(14.6, 6.45))
    fig.subplots_adjust(left=.092, right=.983, top=.745, bottom=.185, wspace=.14)
    fig.text(.03, .905, "Wake error across 24 unseen inlets", weight="bold", size=23)
    fig.text(.031, .839, "Relative velocity error (%)    /    60 cells per diameter as reference    /    lower is better",
             color=DIM, size=12)
    y = np.arange(8)[::-1]
    hi = max(1.2, 1.22*max(max(series(rows, k))*100 for k in ("old_wake", "wake_l2")))
    for i, (family, ax) in enumerate(zip(FAMILIES, axes)):
        items = [r for r in rows if r["profile"] == family]
        ax.spines[:].set_visible(False)
        ax.set_xlim(0, hi)
        ax.set_ylim(-.6, 7.6)
        ax.set_title(LABEL[family], fontsize=14, weight="bold", loc="left", pad=12)
        ax.axvspan(1, hi, facecolor="#FCF2EE", zorder=-2)
        ax.axvline(1, c=RED, ls="--", lw=1.2, alpha=.85)
        ax.set_yticks(y, [f"Re {r['reynolds']}   {r['case'][-1].upper()}" for r in items] if not i else [])
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.tick_params(length=0, labelsize=10.5, pad=8)
        for j, r in zip(y, items):
            old = float(r["old_wake"])*100
            new = float(r["wake_l2"])*100
            ax.axhline(j, c="#DDE5EA", lw=.9, zorder=-1)
            ax.plot([old, new], [j, j], c="#9CADB9", lw=2.4)
            ax.scatter(old, j, s=70, c="white", marker="s", edgecolors=BLUE, lw=1.6, zorder=3)
            col = RED if r["passed"] != "True" else TEAL
            ax.scatter(new, j, s=67, c=col, ec="white", lw=.8, zorder=4)
            left = .74 < max(old, new) < 1.
            x = min(old, new)-.03*hi if left else max(old, new)+.03*hi
            ax.text(x, j, f"{new:.3f}", size=10.0, va="center", ha="right" if left else "left",
                    color=col, weight="bold")
    symbols = [Line2D([], [], marker="s", lw=0, markeredgecolor=BLUE, color="white",
                      markersize=8, markeredgewidth=1.5, label="0.5"),
               Line2D([], [], marker="o", lw=0, color=TEAL, markersize=8, label="0.6 passes all four limits"),
               Line2D([], [], marker="o", lw=0, color=RED, markersize=8, label="0.6 misses a limit"),
               Line2D([], [], color=RED, ls="--", lw=1.2, label="1% wake limit")]
    fig.legend(handles=symbols, loc="lower left", bbox_to_anchor=(.07, .03),
               ncol=4, frameon=False, fontsize=11, columnspacing=2.4)
    fig.text(.965, .057, "Labels show 0.6", color=DIM, ha="right", size=10.5)
    fig.savefig(output, dpi=150)
    plt.close(fig)


def prediction(rows, output):
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.75))
    fig.subplots_adjust(left=.085, right=.973, top=.729, bottom=.21, wspace=.27)
    fig.text(.035, .894, "Does the next-state prediction transfer?", weight="bold", size=21)
    fig.text(.035, .82, "Same input history for both models    /    relative velocity error (%)    /    one step = 0.1 D/U",
             color=DIM, size=11.5)
    for ax, suffix, label in zip(axes, ("", "_fine"), ("Next simulated field", "Independent fine field")):
        old, new = [series(rows, name+suffix)*100 for name in ("temporal", "transport")]
        high = 1.1*max(max(old), max(new))
        ax.spines[:].set_visible(False)
        ax.set_title(label, loc="left", pad=11, fontsize=13.5, weight="bold")
        ax.plot([0,high], [0,high], lw=1.1, c=BLUE, ls="--")
        for j, family in enumerate(FAMILIES):
            use = np.array([r["profile"] == family for r in rows])
            ax.scatter(old[use], new[use], s=67, color=(TEAL, "#446CAA", "#D27B29")[j],
                       marker=("o","s","^")[j], edgecolors="white", linewidths=.7,
                       label=LABEL[family], zorder=3, alpha=.95)
        ax.set(xlim=(0,high), ylim=(0,high))
        ax.set_xlabel("Temporal stencil  (0.5)", labelpad=6, color=DIM)
        ax.set_ylabel("Transport stencil  (0.6)", labelpad=6, color=DIM)
        ax.tick_params(length=0, labelsize=9.5)
        ax.grid(color="#DFE8EC", lw=.8)
        ax.text(.04, .87, f"Lower error in {sum(new<old)} of 24", color=INK, transform=ax.transAxes,
                size=11, weight="bold", bbox=dict(facecolor="white", edgecolor="none", alpha=.85))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5, .008), ncol=3,
               frameon=False, fontsize=10.5)
    fig.savefig(output, dpi=150)
    plt.close(fig)


def snapshot(folder, output, case="random80a"):
    with np.load(folder/f"{case}_transport.npz") as z:
        y, masks = z["wake"], z["masks"]
    with np.load(folder/f"{case}_predictions.npz") as z:
        x = z["wake"]
    with np.load(folder/f"{case}_reference.npz") as z:
        f = z["wake"]
    idx = 149
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.45))
    fig.subplots_adjust(left=.04, right=.988, top=.752, bottom=.065, wspace=.115)
    fig.text(.035, .858, "One prediction inside the closed loop", weight="bold", size=21)
    fig.text(.036, .773, "Random inlet A    /    Re 80    /    frame 150    /    transverse velocity v/U",
             color=DIM, size=11.5)
    fields = (x[idx, :, :, 1], y[idx, :, :, 1], f[idx, :, :, 1])
    scale = max(np.abs(fields).max(), 1e-6)
    for ax, v, label in zip(axes, fields, ("Predicted", "Computed with 0.6", "Uniform reference")):
        ax.imshow(v, extent=[3,10,.6,3.5], origin="lower", cmap="RdBu_r", vmin=-scale, vmax=scale,
                  interpolation="bilinear")
        ax.set_title(label, fontsize=12, pad=9, weight="bold", loc="left")
        ax.set_xticks([3,4,5,6,7,8,9,10])
        ax.set_yticks([1,2,3])
        ax.tick_params(length=0, labelsize=10)
        ax.spines[:].set_visible(False)
    axes[1].stairs(3.5+masks[idx].sum(1)/20, np.linspace(1,3,5), orientation="horizontal",
                   baseline=3, color=INK, lw=1.7)
    fig.text(.04, .065, "Black line marks the fine-grid boundary in the sampled wake.", color=DIM, size=10.5)
    fig.text(.986, .065, f"Axes in diameters    /    blue  −{scale:.2f}      white  0      red  +{scale:.2f}",
             ha="right", color=DIM, size=10.5)
    fig.savefig(output, dpi=145)
    plt.close(fig)


def generate(base, arrays=None):
    rows = load(base/"held")
    if [r["case"] for r in rows] != list(HELD):
        raise ValueError("Expected the complete held-out suite in protocol order")
    timed = load(base/"timed")
    if tuple(r["case"] for r in timed) != TIMED or [r["case"] for r in load(base/"stress")] != list(LONG):
        raise ValueError("Missing timed or stress runs")
    for folder in ("held", "timed"):
        hashes = {(r["case"], r["method"]): r["trace_sha256"] for r in load(base/folder, "scores")}
        if folder == "held":
            known = hashes
        elif any(known.get(k) != v for k,v in hashes.items()):
            raise ValueError("Timed and accuracy trajectories differ")
    write_rows(base/"groups.csv", list(summary(rows, load(base/"held", "scores"))))
    matrix(rows, base/"accuracy.png")
    prediction(rows, base/"forecast.png")
    if arrays:
        snapshot(arrays, base/"wake.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("--arrays", type=Path)
    args = p.parse_args()
    generate(args.base, args.arrays)
