"""Make a self-contained Colab notebook from the frozen experiment sources."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from wake.check_resolution import CODE as SOURCES, FRESH
from wake.inlets import SUITE


def build():
    cells = []

    def add(kind, source, **metadata):
        cell = dict(id=f"flow-{len(cells):03d}", cell_type=kind, metadata=metadata,
                    source=source.strip("\n").splitlines(True))
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)

    add("markdown", """
# Active Wake 0.6 · Generalization to new inlet signals

Run all cells on a CPU. The default reproduces the **Re 80 random inlet A** with three timing rounds. Each case creates a developed flow and a separate fine reference, so a single case can take several minutes. The whole suite takes substantially longer.

Choose **held** for 24 new signals, **stress** for two longer runs, **development** for the earlier seven cases or **timed** for six paired timing experiments. Select **fresh** for the nine separate resolution checks, or choose a single **check_** input. In these checks the parent grid uses 30 cells per diameter at Re 100 and above. Only rapid inputs have timing rounds. Set **REPEATS** to 0 for accuracy only. Tests and scoring run on the VM. No account keys, repository clone or downloaded training fields are needed.

[Protocol](https://github.com/TaeYoon425/active-wake/blob/main/PROTOCOL_V6.md) · [Method and results](https://github.com/TaeYoon425/active-wake/blob/main/METHOD_V6.md) · [Apache-2.0](https://github.com/TaeYoon425/active-wake/blob/main/LICENSE)
""")
    add("code", """
# @title Experiment settings
CASE = "random80a" # @param __CHOICES__
REPEATS = 3 # @param {type:"integer"}
import csv, os, shutil, subprocess, sys, tempfile
from pathlib import Path
from uuid import uuid4
root = Path(tempfile.mkdtemp(prefix="active-wake-generalization-"))
os.chdir(root)
for folder in ("wake", "scripts", "tests"):
    Path(folder).mkdir()
def run(*args):
    env = os.environ.copy()
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        env[key] = "1"
    subprocess.run([sys.executable, "-u", *map(str,args)], cwd=root, env=env, check=True)
print(root)
""".replace("__CHOICES__", json.dumps(["held", "stress", "timed", "development", "fresh", *SUITE, *FRESH])))
    add("markdown", """
## 1. Solver, controller and tests

The model uses six velocity increments and nine spatial differences. Every prediction precedes its target. Four independent refinement fronts can move in response to predicted curvature. The native C++ kernel advances every physical step. Expand the source cells to inspect the implementation.
""", collapsed=True)
    paths = ["wake/"+n for n in ("__init__.py", *SOURCES)]
    paths.extend(["scripts/audit_generalization.py", "tests/test_generalization.py",
                  "scripts/audit_resolution.py", "tests/test_resolution.py"])
    for path in paths:
        add("code", "%%writefile "+path+"\n"+(ROOT/path).read_text(), jupyter={"source_hidden": True})
    add("markdown", """
## 2. Compare solutions to the independent 60-cell reference

The uniform comparators use 20, 30 or 40 cells per diameter. The primary experiment adds 0.5, a stationary front, a current-field front and a prediction-driven front. The fresh experiment compares the prediction-driven front with and without resolution selection. Timings include all online fitting, decisions and grid transfers. One round is suitable for software checks. Use at least three for performance comparisons.
""")
    add("code", """
run("-m", "unittest", "discover", "-s", "tests", "-v")
out = root/("run-"+uuid4().hex[:8])
option = "--group" if CASE in ("held", "stress", "timed", "development") else "--cases"
fresh = CASE == "fresh" or CASE.startswith("check_")
if fresh:
    args = [] if CASE == "fresh" else ["--cases", CASE]
    run("-m", "wake.check_resolution", "--out", out, "--arrays", "--repeats", REPEATS, *args)
    run("scripts/audit_resolution.py", out, "--arrays")
else:
    run("-m", "wake.generalize", option, CASE, "--out", out, "--arrays", "--cache", root/"standards",
        "--repeats", REPEATS)
    run("scripts/audit_generalization.py", out, "--arrays")
""")
    add("markdown", """
## 3. Interpret the results

Shared limits allow 1% relative error in wake velocity and mean drag, 0.05 lift RMSE and 0.02 transverse probe RMSE. Strict parity also requires all errors to be at least as good as those on the coarsest passing uniform grid. Ratios below one indicate a slowdown. Without timings the output lists accuracy only. The three fields below use the first selected case at frame 150.
""")
    add("code", """
import numpy as np
import matplotlib.pyplot as plt
with (out/"summary.csv").open() as f:
    rows = list(csv.DictReader(f))
def ratio(r, name):
    return f"{float(r[name]):.3f}×" if r.get(name) else "—"
for r in rows:
    print(r["case"], "wake", f"{float(r['wake_l2']):.3%}", "passes", r["passed"], "strict", r["strict"],
          "one-step", f"{float(r['transport']):.3%}")
    if REPEATS and r.get("uniform_s"):
        print("  shared", ratio(r,"ratio"), "strict", ratio(r,"strict_ratio"), "from rest", ratio(r,"from_rest"))
case = rows[0]["case"]
fields = []
solver = "resolved" if fresh else "transport"
parent = int(rows[0].get("parent", 20))
for m in ("reference", solver, "predictions"):
    with np.load(out/f"{case}_{m}.npz") as z:
        fields.append(z["wake"][149,:,:,1])
        if m == solver:
            widths = np.rint(z["masks"][149].sum(axis=1)*parent/20)
lim = np.max(np.abs(fields))
fig, axes = plt.subplots(1, 3, figsize=(14, 3), layout="constrained")
for ax, field, title in zip(axes, fields, ("Fine reference", "Moving front", "One-step prediction")):
    im = ax.imshow(field, origin="lower", extent=[3,10,.6,3.5], vmin=-lim, vmax=lim, cmap="RdBu_r")
    ax.set(title=title, xlabel="x / D", ylabel="y / D")
axes[1].stairs(3.5+widths/parent, np.linspace(1,3,5), orientation="horizontal", baseline=3,
               color="#152538", lw=1.6)
fig.colorbar(im, ax=axes, shrink=.75, label="v / U")
plt.show()
""")
    add("markdown", """
## 4. Save data

Download the run before disconnecting. It includes scores, velocity samples, forecasts, masks, timings if requested and source hashes. Multi-case archives can be large.
""")
    add("code", """
path = shutil.make_archive(str(out), "zip", out)
print(path)
try:
    from google.colab import files
except ImportError:
    pass
else:
    files.download(path)
""")
    book = dict(cells=cells, metadata={"kernelspec": {"display_name": "Python 3",
                "name": "python3", "language": "python"}, "language_info": {"name": "python"}},
                nbformat=4, nbformat_minor=5)
    (ROOT/"notebooks/ActiveWake_Generalization.ipynb").write_text(
        json.dumps(book, indent=1, ensure_ascii=False)+"\n")


if __name__ == "__main__":
    build()
