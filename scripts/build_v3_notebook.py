"""Package the tested solver sources into inspectable Colab cells."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"notebooks"/"ActiveWake_Cylinder.ipynb"


def build():
    cells = []

    def add(kind,text,**metadata):
        cell = dict(cell_type=kind, id=f"channel-{len(cells):03d}",metadata=metadata,
                    source=text.strip("\n").splitlines(True))
        if kind=="code":
            cell.update(execution_count=None,outputs=[])
        cells.append(cell)

    add("markdown","""
# Active Wake · Let a wake forecast steer a local grid

Run on **CPU** with **Runtime → Run all**. The notebook compiles the bundled C++17 solver and simulates flow past a cylinder at Re = 100. A phase model and a local vorticity spectrum choose the fine cells. Three fixed resolutions and four refinement policies start from the same developed flow.

The standard benchmark takes several minutes. Switch to **QUICK** for a coarse smoke test. The code, tests and viewer are included. An optional independent comparison downloads the [FEATFLOW reference](https://wwwold.mathematik.tu-dortmund.de/~featflow/en/benchmarks/cfdbenchmarking/flow/dfg_benchmark2_re100.html). [Project](https://github.com/TaeYoon425/active-wake) · [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0)
""")
    add("code","""
# @title 1. Choose an experiment
QUICK = False # @param {type:"boolean"}
REPEATS = 3 # @param {type:"integer"}
CHECK_DFG = False # @param {type:"boolean"}
import csv, os, shutil, subprocess, sys, tempfile
from pathlib import Path
from uuid import uuid4
from IPython.display import Image, display, IFrame
root = Path(tempfile.mkdtemp(prefix="wake-cylinder-"))
os.chdir(root)
for name in ("wake","scripts","tests"):
    Path(name).mkdir()
def run(*args):
    env = os.environ.copy()
    for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
        env[key] = "1"
    subprocess.run([sys.executable,"-u",*map(str,args)],cwd=root,env=env,check=True)
print("Working directory",root)
""")
    add("markdown","""
## 2. Solver, controller and tests

Expand individual cells to inspect the source. Rerun any edited cell before running the experiment.
""",collapsed=True)
    files = ["wake/"+n for n in ("__init__.py","data.py","phase.py","channel.cpp","channel.py",
                                  "local_focus.py","cylinder.py","cylinder_bench.py")]
    files += ["tests/test_channel.py"]+["scripts/"+n for n in
            ("audit_cylinder.py","dfg_check.py","ablate.py","viewer.html","cylinder_report.py")]
    for name in files:
        add("code","%%writefile "+name+"\n"+(ROOT/name).read_text(),jupyter={"source_hidden":True})
    add("markdown","""
## 3. Fit on the past, then step the flow

The model uses six historical readings and two chosen scalar probes. The controller also uses a coarse numerical field. It may refine 24 of 72 wake tiles in addition to a permanent 20-tile cylinder patch. The fine grid advances twice during each coarse step. The reference grid stays outside the feedback loop.
""")
    add("code","""
run("-m","unittest","discover","-s","tests","-v")
out = root/("results-"+uuid4().hex[:8])
opts = ["--d",10,"--spin",500,"--repeats",1] if QUICK else ["--repeats",REPEATS]
run("-m","wake.cylinder_bench","--out",out,*opts)
run("scripts/audit_cylinder.py",out)
""")
    add("markdown","""
## 4. Compare accuracy and runtime

Velocity error is the relative L2 norm over the time-aligned wake. The reference is a finer numerical solution. The timing includes sensing, grid transfer and diagnostics. Common preparation, compilation and one-time fitting are reported separately in the manifest.

**Predictive growth** uses connected tiles. **Predictive front** restricts the shape to smooth row widths. The additional check uses identical growth rules with the forecast removed.
""")
    add("code","""
run("scripts/ablate.py",out)
run("scripts/cylinder_report.py",out)
display(Image(filename=str(out/"comparison.png"),width=1050))
display(Image(filename=str(out/"wake.png"),width=1050))
with (out/"ablation.csv").open() as f:
    for r in csv.DictReader(f):
        print(f"{r['policy']:8s} wake error {float(r['wake_l2']):.3%}    mesh changes {r['remaps']}")
""")
    add("markdown","""
## 5. Compare against a separate finite-element calculation

Enable CHECK_DFG in step 1 to retrieve the official archive. The script verifies its checksum and compares shedding frequency, force statistics and the transverse velocity at (5D, 2D). The pressure outlet approximates the reference outflow condition.
""")
    add("code","""
if CHECK_DFG:
    run("scripts/dfg_check.py",out)
    with (out/"dfg.csv").open() as f:
        for r in csv.DictReader(f):
            print(f"{r['method']:12s} St {float(r['st']):.5f}   mean drag {float(r['cd_mean']):.5f}   peak lift {float(r['cl_max']):.5f}")
""")
    add("markdown","""
## 6. Take the flow home

Extract the ZIP, then open **viewer.html** in a browser to replay all decisions offline. The file also contains the CSV logs, plots and numerical arrays required for the audit.
""")
    add("code","""
archive = shutil.make_archive(str(out),"zip",out)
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
