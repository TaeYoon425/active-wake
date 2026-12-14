"""Bundle visible code cells from the repository without any account credentials."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"notebooks"/"ActiveWake_v2.ipynb"


def build():
    cells = []

    def add(kind, text, **metadata):
        cell = dict(cell_type=kind, metadata=metadata, id=f"v2-{len(cells):03}",
                    source=text.strip("\n").splitlines(True))
        if kind == "code":
            cell.update(outputs=[], execution_count=None)
        cells.append(cell)

    add("markdown", """
# Active Wake 0.2 · Phase inference and 2D flow simulation

Select **Runtime → Run all** on a CPU runtime. Step 3 solves a periodic flow. Step 4 evaluates sensing on a separate cylinder wake and compares simulation times for three periodic flows.

The notebook includes all source code. [Repository](https://github.com/TaeYoon425/active-wake) · [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) · [Wake data](https://github.com/maziarraissi/PINNs/blob/932f50a2d8ef4e80d1456bbae6887a73ff5166ef/main/Data/cylinder_nektar_wake.mat)

The full benchmark downloads the wake data. Clear FULL to run the solver alone. Each run uses a new temporary directory.
""")
    add("code", """
# @title 1. Flow case and benchmark options
CASE = "shear" # @param ["shear", "merger", "decay", "taylor"]
FULL = True # @param {type:"boolean"}
REPEATS = 3 # @param {type:"integer"}
import os, sys, tempfile, subprocess, json, csv, shutil
from pathlib import Path
from uuid import uuid4
from IPython.display import display, Image
ROOT = Path(tempfile.mkdtemp(prefix="active-wake-v2-"))
os.chdir(ROOT)
for name in ("wake", "scripts", "tests"):
    Path(name).mkdir()
def run(*args):
    env = os.environ.copy()
    for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        env[k] = "1"
    subprocess.run([sys.executable, "-u", *map(str, args)], cwd=ROOT, check=True, env=env)
print("Working directory", ROOT)
""")
    add("markdown", """
## 2. Source code
Expand each module to inspect or edit it. After a change, run that cell again before continuing.
""", collapsed=True)
    paths = [*sorted((ROOT/"wake").glob("*.py")), *sorted((ROOT/"tests").glob("*.py")),
             ROOT/"scripts"/"audit_v2.py"]
    for file in paths:
        if file.name in {"test_channel.py", "channel.py", "cylinder.py", "cylinder_bench.py", "local_focus.py",
                         "regimes.py", "test_regimes.py", "sweep.py", "recurrence.py",
                         "resolution.py", "check_resolution.py", "test_resolution.py",
                         "inlets.py", "standards.py", "generalize.py", "test_generalization.py",
                         "transport.py", "guided.py", "study.py", "live.py", "driven.py", "online.py", "test_online.py"}:
            continue
        add("code", "%%writefile "+file.relative_to(ROOT).as_posix()+"\n"+file.read_text(),
            jupyter={"source_hidden": True})
    add("markdown", """
## 3. Incompressible Navier–Stokes simulation in 2D
The solver adjusts the whole grid in response to short waves in the vorticity field. Both directions are periodic. Read the individual color bars when comparing snapshots.
""")
    add("code", """
run("-m", "unittest", "discover", "-s", "tests")
bundle = ROOT / ("outputs-" + uuid4().hex[:6])
demo = bundle/"simulation"
run("-m", "wake.simulate", "--case", CASE, "--out", demo)
display(Image(filename=str(demo/"vorticity.png"), width=1050))
state = json.loads((demo/"run.json").read_text())
print("Peak CFL", round(state["max_cfl"], 4), "  Elapsed", round(state["seconds"], 3), "s")
""")
    add("markdown", """
## 4. Forecast error and simulation time

The left plot compares the error of five-frame forecasts from six past and two current readings. Seeds share a test interval. The right plot shows grid size and speed for three flows.

Compare against the fastest fixed grid whose peak relative errors stay below 0.1% in velocity and 0.5% in vorticity. A ratio above one means the adaptive run was faster on this machine.
""")
    add("code", """
if FULL:
    benchmark = bundle / ("comparison-" + uuid4().hex[:6])
    run("-m", "wake.benchmark", "--out", benchmark, "--repeats", REPEATS)
    run("scripts/audit_v2.py", benchmark, "--replay")
    display(Image(filename=str(benchmark/"comparison.png"), width=1100))
    with (benchmark/"summary.csv").open() as f:
        for row in csv.DictReader(f):
            print(f"{row['method']:18s} Mean NRMSE {float(row['nrmse']):.4f}   Extra readings {float(row['mean_extra']):.2f}")
""")
    add("markdown", """
## 5. Inspect grid changes and observations
Review the solver steps where the grid changed. The FRAME control refers to the separate wake dataset.
""")
    add("code", """
# @title Inspect a test frame
FRAME = 177 # @param {type:"slider", min:166, max:194, step:1}
import numpy as np
with np.load(demo/"spectra.npz") as f:
    sizes = f["sizes"]
    for j in np.r_[0, np.flatnonzero(np.diff(sizes))+1]:
        print(f"Step {j:3d}  grid {sizes[j]} × {sizes[j]}")
if FULL:
    with (benchmark/"observations.csv").open() as f:
        chosen = next(r for r in csv.DictReader(f) if int(r["frame"])==FRAME
                      and r["method"]=="phase_active" and r["seed"]=="17")
    with np.load(benchmark/"phase.npz") as model:
        for a in chosen["actions"].split():
            x, y, component = model["layout"][int(a)]
            print(f"Frame {FRAME}  x={x:.2f}, y={y:.2f}, component {'uv'[int(component)]}")
        value = float(chosen["predicted_z"])*model["std"][-1]+model["mean"][-1]
        print(f"Predicted mean v at frame {FRAME+5}  {value:.5f}")
""")
    add("markdown", """
## 6. Save the results
The ZIP contains the numerical solution, diagnostics and plots. The full benchmark also saves the fitted phase model and observation logs.
""")
    add("code", """
archive = shutil.make_archive(str(bundle), "zip", bundle)
try:
    from google.colab import files
except ImportError:
    print(archive)
else:
    files.download(archive)
""")
    return {"cells": cells, "nbformat":4, "nbformat_minor":5, "metadata":{
        "kernelspec":{"name":"python3", "display_name":"Python 3", "language":"python"},
        "language_info":{"name":"python"}, "colab":{"name":OUT.name, "provenance":[]}}}


if __name__ == "__main__":
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(build(), indent=1, ensure_ascii=False)+"\n", encoding="utf-8")
