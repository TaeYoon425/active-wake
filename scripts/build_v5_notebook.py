"""Build the standalone CPU notebook directly from the tested modules."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def build():
    cells = []

    def add(kind,source,**metadata):
        cell = dict(id=f"online-{len(cells):03d}",cell_type=kind,metadata=metadata,
                    source=source.strip("\n").splitlines(True))
        if kind=="code":
            cell.update(execution_count=None,outputs=[])
        cells.append(cell)

    add("markdown","""
# Active Wake 0.5 · Online prediction of aperiodic wakes

Select **Runtime → Run all** on a CPU. A C++17 compiler, Python, NumPy, SciPy and Matplotlib are required. The notebook runs locally in the runtime, generates its own data and needs no keys. The default repeats the Re 80 comparison on a changing-frequency inlet. Allow several minutes. The full study takes longer.

[Protocol](https://github.com/TaeYoon425/active-wake/blob/main/PROTOCOL_V5.md) · [Results and source](https://github.com/TaeYoon425/active-wake) · [Apache-2.0](https://github.com/TaeYoon425/active-wake/blob/main/LICENSE)
""")
    add("code","""
# @title Experiment settings
CASE = "chirp80" # @param ["ramp60","chirp80","gust100","random120","random150","all"]
REPEATS = 3 # @param {type:"integer"}
REPLICATION = True # @param {type:"boolean"}
import csv, os, shutil, subprocess, sys, tempfile
from pathlib import Path
from uuid import uuid4
root = Path(tempfile.mkdtemp(prefix="active-wake-online-"))
os.chdir(root)
for folder in ("wake","scripts","tests"):
    Path(folder).mkdir()
def run(*args):
    env = os.environ.copy()
    for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
        env[key] = "1"
    subprocess.run([sys.executable,"-u",*map(str,args)],cwd=root,env=env,check=True)
print(root)
""")
    add("markdown","""
## 1. Inspect the numerical kernel, learning rule and tests

The model fits a short history of velocity increments during the rollout. It receives only observed velocity fields. Inlet values are private to the physical integrator. Both the uniform and nested grids integrate every lattice step. Expand any module to inspect its source.
""",collapsed=True)
    for path in ["wake/"+name for name in (
        "__init__.py","data.py","phase.py","channel.cpp","channel.py","local_focus.py",
        "cylinder.py","cylinder_bench.py","regimes.py","sweep.py","unsteady.cpp",
        "driven.py","online.py","live.py","study.py")]+["scripts/audit_online.py","tests/test_online.py"]:
        add("code","%%writefile "+path+"\n"+(ROOT/path).read_text(),jupyter={"source_hidden":True})
    add("markdown","""
## 2. Fit online and verify all timed runs

**REPLICATION** compares the published uniform 30-cell baseline with the earlier phase policy and the new model. Turn it off to include 20 and 40 cells per diameter and a current-field control. Use three or more rounds for timing. Selecting **all** runs all five conditions. The reference uses 60 cells per diameter. A one-round run is a software check.

A shared tolerance allows 1% relative error in wake velocity and mean drag, 0.05 lift RMSE and 0.02 transverse velocity RMSE. Strict parity also requires every metric to be at least as accurate as the passing baseline. Timing includes online fitting and grid changes. A second ratio includes shared flow development.
""")
    add("code","""
run("-m","unittest","discover","-s","tests","-v")
out = root/("run-"+uuid4().hex[:8])
args = ["--out",out,"--arrays","--reference-cache",root/"reference","--repeats",REPEATS]
if CASE!="all":
    args += ["--cases",CASE]
if REPLICATION:
    args += ["--replication"]
run("-m","wake.study",*args)
run("scripts/audit_online.py",out,"--arrays")
""")
    add("markdown","""
## 3. Compare errors and times

The table distinguishes error limits from a strict comparison. The plot shows the predicted transverse velocity and the next computed state at frame 150. The color scale is shared across velocity fields. The prediction error has its own scale.
""")
    add("code","""
import numpy as np
import matplotlib.pyplot as plt
with (out/"summary.csv").open() as f:
    rows = list(csv.DictReader(f))
def ratio(r,k):
    return f"{float(r[k]):.3f}×" if r.get(k) else "unqualified"
for r in rows:
    print(r["case"],"shared",ratio(r,"tolerance_ratio"),"strict",ratio(r,"strict_ratio"),
          "with spin-up",ratio(r,"from_rest"),"prediction",f"{float(r['model']):.3%}")
case = rows[0]["case"]
pred = np.load(out/f"{case}_predictions.npz")["wake"][149,:,:,1]
actual = np.load(out/f"{case}_world.npz")["wake"][149,:,:,1]
lim = max(np.abs(pred).max(),np.abs(actual).max())
fig, axes = plt.subplots(1,3,figsize=(13,3),layout="constrained")
for ax,z,k,v in zip(axes,[pred,actual,pred-actual],["One-step prediction","Computed next field","Prediction minus field"],
                     [lim,lim,np.abs(pred-actual).max()]):
    im = ax.imshow(z,origin="lower",extent=[3,10,.6,3.5],vmin=-v,vmax=v,cmap="RdBu_r")
    ax.set(title=k,xlabel="x / D",ylabel="y / D")
    fig.colorbar(im,ax=ax,shrink=.6)
plt.show()
""")
    add("markdown","""
## 4. Save the verified results

The archive includes the numerical arrays, per-frame diagnostics, complete timing rounds, mesh masks and source hashes. Download it from the runtime before disconnecting.
""")
    add("code","""
path = shutil.make_archive(str(out),"zip",out)
print(path)
try:
    from google.colab import files
except ImportError:
    pass
else:
    files.download(path)
""")
    notebook = dict(cells=cells,metadata={"kernelspec":{"display_name":"Python 3","name":"python3",
                     "language":"python"},"language_info":{"name":"python"}},nbformat=4,nbformat_minor=5)
    (ROOT/"notebooks/ActiveWake_Online.ipynb").write_text(
        json.dumps(notebook,indent=1,ensure_ascii=False)+"\n")


if __name__=="__main__":
    build()
