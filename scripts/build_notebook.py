"""Generate an inspectable, standalone notebook from the tested source files."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "ActiveWake.ipynb"


def build():
    cells = []

    def add(kind, source, **meta):
        cell = dict(cell_type=kind, id=f"wake-{len(cells):02d}", metadata=meta,
                    source=source.strip("\n").splitlines(keepends=True))
        if kind == "code":
            cell.update(outputs=[], execution_count=None)
        cells.append(cell)

    add("markdown", """
# Active Wake · Predicting a cylinder wake from sparse observations

Use six historical readings to choose which **u** or **v** component to read next. Predict the mean transverse velocity at 220 downstream locations five frames ahead.

In Colab, select **Runtime → Run all**. The default experiment uses five seeds on CPU. The notebook contains the code and downloads the [source data](https://github.com/maziarraissi/PINNs/blob/932f50a2d8ef4e80d1456bbae6887a73ff5166ef/main/Data/cylinder_nektar_wake.mat) with checksum verification.

Seeds vary the training and sensor noise for one numerical trajectory. This experiment measures prediction accuracy on that trajectory.
""")
    add("code", """
# @title 1. Experiment settings
SOURCE = "cylinder" # @param ["cylinder", "synthetic"]
STEPS = 400 # @param {type:"integer"}
SEEDS = [17, 37, 73, 101, 137] # @param {type:"raw"}
NOISE = 0.10 # @param {type:"number"}
EPSILON = 0.10 # @param {type:"number"}
DEVICE = "cpu" # @param ["cpu", "auto"]
import os, sys, tempfile, subprocess
from pathlib import Path
import torch, numpy, scipy, matplotlib
ROOT = Path(tempfile.mkdtemp(prefix="active-wake-"))
os.chdir(ROOT)
for folder in ("wake", "tests", "scripts"):
    Path(folder).mkdir()
print("Working directory", ROOT, " / PyTorch", torch.__version__)
""")
    add("markdown", """
## 2. Source code
Expand a cell to inspect a module. The files go into a temporary directory. After editing, run the modified cell and continue from step 3.
""", collapsed=True)
    modules = ("__init__", "baselines", "data", "experiment", "model", "policy", "report", "run")
    sources = [ROOT/"wake"/f"{name}.py" for name in modules]
    sources += [ROOT/"tests"/"test_protocol.py", ROOT/"scripts"/"verify.py"]
    for file in sources:
        name = file.relative_to(ROOT).as_posix()
        add("code", f"%%writefile {name}\n"+file.read_text(),
            cellView="form", jupyter={"source_hidden": True})
    add("markdown", """
## 3. Training and evaluation
Split the time axis into training, validation and test intervals. All ensemble policies share a model. Select up to eight current readings and tune the stopping rule on validation data.
""")
    add("code", """
def run(*args):
    subprocess.run([sys.executable, "-u", *map(str, args)], check=True, cwd=ROOT)

run("-m", "unittest", "discover", "-s", "tests", "-v")
from uuid import uuid4
result = ROOT / ("run-" + uuid4().hex[:8])
run("-m", "wake.run", "--source", SOURCE, "--steps", STEPS, "--noise", NOISE,
    "--epsilon", EPSILON, "--device", DEVICE, "--seeds", *SEEDS, "--out", result)
run("scripts/verify.py", result, "--replay")
""")
    add("markdown", """
## 4. Sensing cost and error
NRMSE divides test RMSE by the training target standard deviation. Lower is better. The shaded band shows variation across seeds. The dashed line marks the target and the orange diamond shows adaptive stopping. On the right, inspect an example forecast and the most frequent first choices.
""")
    add("code", """
import csv, json
from IPython.display import Image, display
def read_csv(name):
    with (result / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))
summary = read_csv("summary.csv")
display(Image(filename=str(result / "tradeoff.png"), width=1050))
print("Policy             Mean readings    NRMSE    Passing seeds")
for r in summary:
    if r["budget"] in ("2", "stop"):
        print(f"{r['method']:16s} {float(r['extra']):10.2f}   {float(r['nrmse']):.4f}   "
              f"{r['seeds_meeting_target']}/{r['seeds']}")
""")
    add("markdown", """
## 5. Replay a decision
Pick a zero-based seed index, frame and policy, then rerun the cell. Adaptive stopping sets its own budget. The log contains the actual values for scoring.
""")
    add("code", """
# @title Inspect a forecast and its sensor sequence
SEED_INDEX = 0 # @param {type:"integer"}
FRAME = 177 # @param {type:"slider", min:166, max:194, step:1}
METHOD = "goal" # @param ["fixed", "random", "uncertainty", "goal", "adaptive", "ridge"]
BUDGET = 2 # @param {type:"slider", min:0, max:8, step:1}
budget = "stop" if METHOD == "adaptive" else str(BUDGET)
sensors = read_csv("sensors.csv")
seed = SEEDS[SEED_INDEX]
row = next(r for r in read_csv("predictions.csv")
           if int(r["frame"]) == FRAME and int(r["seed"]) == seed
           and r["method"] == METHOD and r["budget"] == budget)
print(f"Seed {seed} · 6 historical readings + {row['extra']} current readings")
for j, a in enumerate(row["actions"].split(), 1):
    sensor = sensors[int(a)]
    print(f"Choice {j}   x={float(sensor['x']):.2f}   y={float(sensor['y']):.2f}   "
          f"component {sensor['component']}")
print(f"Mean v at frame {row['target_frame']}   predicted {float(row['predicted']):.5f}   "
      f"actual {float(row['actual']):.5f}")
""")
    add("markdown", """
## 6. Save the results
Save the ZIP before the session ends. It contains CSV files, configuration, plots and model checkpoints. The original MAT file stays separate.
""")
    add("code", """
import shutil
archive = shutil.make_archive(str(result), "zip", result)
try:
    from google.colab import files
except ImportError:
    print(archive)
else:
    files.download(archive)
""")
    return dict(cells=cells, nbformat=4, nbformat_minor=5, metadata={
        "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
        "language_info": {"name": "python"},
        "colab": {"name": "ActiveWake.ipynb", "provenance": []}})


if __name__ == "__main__":
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(build(), ensure_ascii=False, indent=1)+"\n", encoding="utf-8")
