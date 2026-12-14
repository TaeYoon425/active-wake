"""Draw an offline benchmark summary from measured values."""
from pathlib import Path
import numpy as np


def overview(out, meta, wake, flows, history):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, grey, teal, orange = "#132d44", "#587082", "#00786e", "#b44b24"
    labels = {"merger": "Vortex merger", "decay": "Decaying flow",
              "shear": "Shear layers", "taylor": "Taylor–Green"}
    palette = ["#136f74", "#556baf", "#c56231"]
    with plt.rc_context({"font.size": 10, "text.color": ink, "axes.labelcolor": grey,
                         "xtick.color": grey, "ytick.color": grey, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#bdc9d3"}):
        fig = plt.figure(figsize=(13, 7.5), facecolor="white")
        gs = fig.add_gridspec(2, 2, left=.15, right=.96, bottom=.15, top=.80,
                              width_ratios=[1, 1.07], wspace=.43, hspace=.62)
        ax, b, c = fig.add_subplot(gs[:, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1])
        title = "Synthetic smoke test" if meta["smoke"] else "Wake prediction and adaptive flow simulation"
        fig.text(.04, .922, title, fontsize=19, weight="bold")
        fig.text(.04, .867, f"Active Wake   /   CPU   /   {len(meta['wake']['seeds'])} seed(s) for sensing"
                 f"   /   {meta['flow']['repeats']} timed run(s) per flow and grid", color=grey, fontsize=11)
        methods = {"legacy_goal": "GRU · active", "ridge": "Ridge · fixed", "legacy_fixed": "GRU · fixed",
                   "phase_original": "Phase · old sites", "phase_static": "Phase · designed",
                   "phase_active": "Phase · active"}
        vals = {r["method"]: r for r in wake}
        x = [vals[key]["nrmse"] for key in methods]
        sd = [float(vals[key]["nrmse_sd"] or 0.) for key in methods]
        positions = np.arange(len(x))
        ax.barh(positions, x, height=.56, color=["#8ca2b5"]*3+["#86bcb6", "#449993", teal])
        ax.errorbar(x, positions, xerr=sd, fmt="none", color=ink, lw=1.3, capsize=3)
        ax.set_yticks(positions, list(methods.values()))
        ax.invert_yaxis()
        limit = max(np.add(x, sd))
        ax.set_xlim(0, limit*1.28)
        for i, (v, err) in enumerate(zip(x, sd)):
            ax.text(v+err+.025*limit, i, f"{v:.4f}", va="center", weight="bold", size=9.5)
        ax.set_xlabel("Test NRMSE   /   lower is better")
        ax.set_title("Two extra readings per forecast", weight="bold", loc="left", pad=13)
        ax.grid(axis="x", color="#e5ebef")
        ax.set_axisbelow(True)
        cases = meta["flow"]["cases"]
        for idx, (name, info) in enumerate(cases.items()):
            subset = [r for r in history if r["case"]==name]
            b.step([row["time"] for row in subset], [row["side"] for row in subset],
                   where="post", color=palette[idx], lw=2, label=labels[name])
            speed = info["speedup"]
            if speed is not None:
                c.barh(idx, speed, color=palette[idx], height=.55)
                c.text(speed+.035, idx, f"{speed:.2f}×", va="center", weight="bold")
            else:
                c.text(.06, idx, "Accuracy gate failed", va="center", color=orange)
        b.set_title("Grid resolution over time", loc="left", weight="bold", pad=10)
        b.set(xlabel="Simulation time", ylabel="Grid side")
        b.set_yticks(meta["flow"]["focus"]["levels"])
        b.grid(axis="y", color="#e5ebef")
        b.legend(ncol=3, frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(.5, 1.04))
        b.set_ylim(0, max(meta["flow"]["focus"]["levels"])*1.27)
        c.set_title("Speed relative to fastest eligible fixed grid", loc="left", weight="bold", pad=10)
        c.set_yticks(range(len(cases)), [labels[k] for k in cases])
        c.invert_yaxis()
        c.set_xlim(0, max([1.] + [v["speedup"] or 0. for v in cases.values()])*1.25)
        c.axvline(1, color=ink, ls="--", lw=1)
        c.set_xlabel("Fixed time / adaptive time   (median)")
        fig.text(.04,.05, "Whiskers = ±1 seed SD.    CFD error limits: 0.1% velocity, 0.5% vorticity."
                 "    The two experiments use different flows.", color=grey, size=9.5)
        fig.savefig(Path(out)/"comparison.png", dpi=160)
        plt.close(fig)
