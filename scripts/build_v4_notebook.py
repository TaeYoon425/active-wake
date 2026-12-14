"""Create a standalone English notebook with the exact local CFD code."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"notebooks"/"ActiveWake_Sweep.ipynb"


def build():
    cells = []

    def add(kind,text,**metadata):
        cell = dict(cell_type=kind,id=f"sweep-{len(cells):03d}",metadata=metadata,
                    source=text.strip("\n").splitlines(True))
        if kind=="code":
            cell.update(execution_count=None,outputs=[])
        cells.append(cell)

    add("markdown","""
# Active Wake 0.4 · How fast is a wake simulation at a shared accuracy target?

Run **Runtime → Run all** on a Colab CPU. This notebook compiles a C++17 kernel. It needs NumPy and SciPy. It generates its own flow and uses no credentials or external dataset.

The default runs one real Reynolds-100 case with three rounds. The full sweep takes substantially longer. A one-round smoke test checks the software only. [Protocol](https://github.com/TaeYoon425/active-wake/blob/main/PROTOCOL_V4.md) · [Code and license](https://github.com/TaeYoon425/active-wake)
""")
    add("code","""
# @title 1. Experiment
CASE = "re100" # @param ["re20","re60","re80","re100","re150","skew100","pulse100","mixed120","all"]
REPEATS = 3 # @param {type:"integer"}
CYCLE_STUDY = False # @param {type:"boolean"}
MIXED_RETEST = False # @param {type:"boolean"}
import csv, os, shutil, subprocess, sys, tempfile
from pathlib import Path
from uuid import uuid4
root = Path(tempfile.mkdtemp(prefix="active-wake-sweep-"))
os.chdir(root)
for folder in ("wake","scripts","tests"):
    Path(folder).mkdir()
def run(*args):
    env = os.environ.copy()
    for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
        env[key] = "1"
    subprocess.run([sys.executable,"-u",*map(str,args)],cwd=root,env=env,check=True)
def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))
print("Working directory",root)
""")
    add("markdown","""
## 2. Embedded source and tests

Expand a cell to inspect or edit its module. Rerun that cell to write a change. Use a fresh reference directory after changing the solver.
""",collapsed=True)
    names = ["wake/"+n for n in ("__init__.py","data.py","phase.py","channel.cpp","channel.py",
                 "local_focus.py","cylinder.py","cylinder_bench.py","regimes.py","sweep.py","recurrence.py")]
    names += ["tests/test_regimes.py","tests/test_channel.py","scripts/audit_sweep.py",
              "scripts/cycle_study.py","scripts/mixed_inlet.py"]
    for name in names:
        add("code","%%writefile "+name+"\n"+(ROOT/name).read_text(),jupyter={"source_hidden":True})
    add("markdown","""
## 3. Direct time integration

The direct sweep compares uniform grids, a moving 24-tile policy and a variable tile budget. It checks four errors against a separate 60-cell-per-diameter solution. Timing includes grid decisions, transfers and diagnostic samples. The manifest records preparation costs separately.

All four limits must pass. Wake velocity and mean drag each allow 1% relative error. Lift and downstream transverse velocity allow RMSE 0.05 and 0.02 respectively. Strict parity additionally requires all four errors to be no higher than the fastest qualifying uniform solver. Timings below one indicate a slowdown.
""")
    add("code","""
run("-m","unittest","discover","-s","tests")
bundle = root/("results-"+uuid4().hex[:8])
out = bundle/"direct"
cache = root/("reference-"+uuid4().hex[:8])
cases = ["re20","re60","re80","re100","re150","skew100","pulse100"] if CASE=="all" else [CASE]
run("-m","wake.sweep","--cases",*cases,"--out",out,"--reference-cache",cache,
    "--spin",1300 if CASE=="mixed120" else 1000,"--repeats",REPEATS)
run("scripts/audit_sweep.py",out)
for r in read(out/"summary.csv"):
    ratio = f"{float(r['speedup']):.2f}×" if r.get("speedup") else "unqualified"
    print(f"{r['case']:10}  wake {float(r['adaptive_error']):.3%}   ratio {ratio}   strict {r['strict']}")
""")
    add("markdown","""
## 4. Optional cycle jumps

For constant inlet velocity only, estimate the shedding period from a simulated prefix. A separate field check can veto a jump. A successful jump reconstructs the skipped samples from a previous cycle, then resumes numerical integration. Compare this shortcut on both uniform and adaptive grids.
""")
    add("code","""
valid = [c for c in cases if c in ("re60","re80","re100","re150","skew100")]
if CYCLE_STUDY and valid:
    cycles = bundle/"cycles"
    run("scripts/cycle_study.py","--cases",*valid,"--out",cycles,"--reference-cache",cache,"--repeats",REPEATS)
    run("scripts/audit_sweep.py",cycles)
    for r in read(cycles/"summary.csv"):
        print(r["case"],r["method"],"reconstructed frames",r["frames"],"ratio",r.get("speedup") or "unqualified")
elif CYCLE_STUDY:
    print("No eligible constant-inlet wake in this selection.")
""")
    add("markdown","""
## 5. Optional mixed-inlet follow-up

The first mixed-inlet test missed the velocity threshold. This experiment compares 70% and 80% forecast coverage in the original and a later time window. It uses two new reference calculations and may take several minutes.
""")
    add("code","""
if MIXED_RETEST:
    extra = bundle/"mixed"
    run("scripts/mixed_inlet.py","--out",extra,"--reference-cache",cache,"--repeats",REPEATS)
    run("scripts/audit_sweep.py",extra)
    for r in read(extra/"summary.csv"):
        print(r["case"],r["method"],r.get("speedup") or "unqualified")
""")
    add("markdown","""
## 6. Save
Download the per-frame error terms, timing rounds, decisions and metadata. Full reference fields stay in the temporary runtime.
""")
    add("code","""
archive = shutil.make_archive(str(bundle),"zip",bundle)
try:
    from google.colab import files
except ImportError:
    print(archive)
else:
    files.download(archive)
""")
    return dict(cells=cells,nbformat=4,nbformat_minor=5,metadata={
        "kernelspec":{"name":"python3","display_name":"Python 3","language":"python"},
        "language_info":{"name":"python"},"colab":{"name":OUT.name,"provenance":[]}})


if __name__=="__main__":
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(build(),ensure_ascii=False,indent=1)+"\n",encoding="utf-8")
