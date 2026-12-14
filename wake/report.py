"""Descriptive variation across seeds, not confidence intervals over independent flows."""
from collections import defaultdict
import numpy as np


def aggregate(scores):
    groups = defaultdict(list)
    for row in scores:
        groups[row["method"], row["budget"]].append(row)
    summary = []
    for (method, budget), rows in groups.items():
        n = len(rows)
        result = dict(method=method, budget=budget, seeds=n)
        for field in ("extra", "total", "nrmse", "rmse", "mae"):
            values = [r[field] for r in rows]
            result[field] = float(np.mean(values))
            result[field+"_sd"] = float(np.std(values, ddof=1)) if n > 1 else ""
        result["seeds_meeting_target"] = sum(r["meets_epsilon"] for r in rows)
        summary.append(result)
    return summary


def plot(summary, predictions, series, cfg):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from matplotlib.ticker import MaxNLocator

    ink, slate, teal, orange = "#162E46", "#586E82", "#007E75", "#C85222"
    colors = {"fixed": "#5067AD", "random": "#9E739A", "uncertainty": "#C58918",
              "goal": teal, "ridge": ink}
    labels = {"fixed": "Fixed", "random": "Random", "uncertainty": "Uncertainty",
              "goal": "Goal-directed", "ridge": "Fixed + ridge"}
    with plt.rc_context({"font.size": 10, "text.color": ink, "axes.labelcolor": slate,
                         "xtick.color": slate, "ytick.color": slate, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#C2CED8"}):
        fig = plt.figure(figsize=(13, 7.4), facecolor="white")
        gs = fig.add_gridspec(2, 2, width_ratios=[1.2, 1], left=.075, right=.965,
                              bottom=.16, top=.79, wspace=.26, hspace=.55)
        ax, signal, loc = fig.add_subplot(gs[:, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1])
        title = "Cylinder wake" if cfg.source == "cylinder" else "Synthetic signal  /  pipeline check"
        fig.text(.055, .922, f"{title}     |     Forecast accuracy and observation cost",
                 fontsize=19, weight="bold")
        fig.text(.055, .87, f"Downstream mean v at t + {cfg.horizon} frames    /    "
                 f"{cfg.history} past readings per forecast    /    {len(cfg.seeds)} seed(s)    /    "
                 f"Sensor noise = {cfg.noise:g} × training SD", color=slate, fontsize=11)
        for panel in (ax, signal):
            panel.grid(axis="y", color="#E4EBF1", linewidth=.8)
            panel.set_axisbelow(True)
        ax.axhline(cfg.epsilon, linestyle=(0, (3, 3)), color=slate, linewidth=1)
        for name in colors:
            subset = sorted((r for r in summary if r["method"] == name), key=lambda r:r["extra"])
            k, y = [r["extra"] for r in subset], np.array([r["nrmse"] for r in subset])
            ax.plot(k, y, "o-" if name != "ridge" else "s--", color=colors[name],
                    label=labels[name], lw=2.7 if name == "goal" else 1.6, ms=4.5)
            if name == "goal" and len(cfg.seeds) > 1:
                sd = np.array([r["nrmse_sd"] for r in subset])
                ax.fill_between(k, np.maximum(y-sd, 0), y+sd, color=teal, alpha=.10, linewidth=0)
        adaptive = next(r for r in summary if r["method"] == "adaptive")
        ax.scatter(adaptive["extra"], adaptive["nrmse"], marker="D", s=86, zorder=6,
                   facecolor=orange, edgecolor="white", label="Goal + stop")
        ax.set(xlabel="Extra scalar readings at t", ylabel="Test NRMSE    (lower is better)")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_ylim(bottom=0)
        ax.set_title("Mean error by budget", loc="left", weight="bold", pad=10)
        ax.legend(frameon=False, ncol=2, fontsize=9, loc="best")

        rows = [r for r in predictions if r["method"]=="adaptive" and r["seed"]==cfg.seeds[0]]
        frames = [r["target_frame"] for r in rows]
        signal.plot(frames, [r["actual"] for r in rows], color=ink, lw=2, label="Reference")
        signal.plot(frames, [r["predicted"] for r in rows], color=orange, lw=1.6,
                    marker="o", ms=3, label="Goal + stop")
        signal.set(xlabel="Target frame", ylabel="Mean v")
        signal.set_title(f"Adaptive forecast   /   seed {cfg.seeds[0]}", loc="left", weight="bold", pad=10)
        signal.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
        signal.legend(frameon=False, ncol=1, fontsize=9, loc="best")

        first = [int(r["actions"]) for r in predictions if r["method"]=="goal" and r["budget"]==1]
        freq = np.bincount(first, minlength=len(series.layout)) / len(first)
        loc.add_patch(Rectangle((6.5,-.4), 1.5, .8, color="#D6EDE9"))
        loc.text(7.25, 0, "Target", ha="center", va="center", color=teal, size=9)
        for c, color, label in ((0, "#5067AD", "u"), (1, teal, "v")):
            ids = series.layout[:, 2] == c
            xy = series.layout[ids, :2]
            loc.scatter(xy[:, 0] + (2*c-1)*.14, xy[:, 1],
                        s=13+1100*freq[ids], color=color, alpha=.9, label=label)
        loc.scatter(*series.reference, marker="*", s=110, c=orange)
        loc.set(xlim=(1,8), ylim=(-1.4,1.55), xlabel="Streamwise position x", ylabel="y")
        loc.set_title("First goal-directed reading   /   frequency", loc="left", weight="bold", pad=10)
        loc.legend(frameon=False, ncol=2, loc="upper right", fontsize=9, markerscale=.6)
        note = f"Dashed horizontal line = NRMSE target {cfg.epsilon:g}."
        if len(cfg.seeds)>1:
            note += "   Teal band = ±1 seed SD."
        fig.text(.055, .062, note + "   Star = history probe.   Paired u, v markers are offset for readability.",
                 color=slate, size=9.5)
        fig.savefig(cfg.out / "tradeoff.png", dpi=160)
        plt.close(fig)
