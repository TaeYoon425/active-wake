# Active Wake

**A phase model steers local grid refinement in a two-dimensional cylinder wake.** A C++17 lattice Boltzmann solver advances the flow. A Python controller estimates the vortex-shedding phase, predicts where short waves will develop, and moves a fine grid to those locations.

[Open in Colab](https://colab.research.google.com/github/TaeYoon425/active-wake/blob/main/notebooks/ActiveWake_Cylinder.ipynb) · [Numerical method](METHOD_V3.md) · [Benchmark logs](benchmarks/v3) · [Apache-2.0](LICENSE)

![Two simulated wake fields showing a fixed cylinder patch, moving tiles and selected probes](benchmarks/v3/convergence/wake.png)

The green outlines enclose fine cells. A permanent patch protects the cylinder boundary. The controller chooses 24 additional half-diameter tiles from 72 candidates. The two yellow points mark the scalar readings used to update the phase estimate. Grid placement also uses the computed coarse velocity field.

## What changed in 0.3

The [previous version](V2.md) tested phase inference and global spectral refinement separately. Here they share one simulation. The controller predicts activity 0.2 diameter transit times ahead, blends it with a local spectral estimate and regrids **before** the next integration interval. The fine solution feeds back into the coarse flow and the next decision. The biological inspiration is selective sensing under a limited sampling budget.

In the primary test the grid had 20 cells per cylinder diameter, rising to 40 on **12.20%** of the channel area. Fine cells take two steps per coarse step. The base grid still runs everywhere. The current implementation saves computation while allocating a full fine buffer for indexing.

## Results at Re = 100

On a Colab CPU, predictive growth took **13.89 s** versus **20.25 s** for a uniform 30-cell grid. Its time-aligned wake velocity error fell from **0.571% to 0.486%**. That is a **1.46× speedup** and **14.9% lower relative L2 error** for this comparison. The uniform 40-cell grid was more accurate. Uniform 20 was faster.

| Method | Wake error | Median time | Range across 3 runs | Grid changes |
|---|---:|---:|---:|---:|
| Uniform 20 | 3.051% | 6.29 s | 5.71–6.63 s | 0 |
| Uniform 30 | 0.571% | 20.25 s | 19.50–20.53 s | 0 |
| Uniform 40 | 0.289% | 45.66 s | 45.46–46.27 s | 0 |
| Fixed front | 1.058% | 12.80 s | 12.73–12.95 s | 0 |
| Reactive front | 0.973% | 13.04 s | 13.02–13.17 s | 58 |
| Predictive front | 0.998% | 13.27 s | 13.22–13.28 s | 52 |
| **Predictive growth** | **0.486%** | **13.89 s** | **13.87–13.99 s** | **99** |

![Errors and elapsed time measured on a Colab CPU](benchmarks/v3/colab/comparison.png)

All methods use the same numerical kernel and initial flow. Uniform labels specify cells per diameter. The reference has 60. The field score covers 120 matching snapshots on a common diagnostic grid. The three [timing rounds](benchmarks/v3/colab/times.csv) shuffle execution order. Sensing, transfers, stepping and diagnostics count toward elapsed time. The predictive growth controller itself used a median 0.52 s including regridding.

The [manifest](benchmarks/v3/colab/manifest.json) reports separate preparation costs. Compilation took 2.39 s, initial flow development 28.13 s, training history collection 4.99 s and fitting 0.20 s. Charging the last two to a single predictive run brings its cost to 19.08 s before compilation and spin-up. Grid updates fell from 2.289 billion on uniform 40 to 547.5 million with predictive growth. The latter was 3.29× faster at a higher error.

### How much did the forecast help?

A [separate run with an 80-cell reference](benchmarks/v3/convergence/summary.csv) measured 0.500% for predictive growth, 0.609% for uniform 30 and 0.329% for uniform 40. The [matched comparison](benchmarks/v3/convergence/ablation.csv) held the tile budget and connected growth rule fixed. Replacing the forecast by current activity and its recent trend raised error to 0.775%. A time-averaged layout gave 1.053%. Adding the forecast reduced error by 35.5% relative to the live rule on that run.

With a smooth front constraint, prediction slightly increased error compared with the reactive front. At the coarser 10-to-20 smoke-test resolution, a fixed front also beat predictive growth. These results depend on resolution, grid geometry and the metric. We highlighted predictive growth after comparing the variants.

### Independent numerical check

The [DFG 2D-2 benchmark](https://wwwold.mathematik.tu-dortmund.de/~featflow/en/benchmarks/cfdbenchmarking/flow/dfg_benchmark2_re100.html) supplies a separate finite-element reference. The [comparison](benchmarks/v3/colab/dfg.csv) uses the official level 6, dt4 force and probe series.

| Quantity | FEATFLOW | Predictive growth | Absolute relative difference |
|---|---:|---:|---:|
| Strouhal number | 0.301841 | 0.301060 | 0.259% |
| Mean drag coefficient | 3.19589 | 3.23351 | 1.177% |
| Peak positive lift coefficient | 0.98657 | 0.99288 | 0.640% |

The simulated outlet approximates the benchmark's natural outflow. Interface transfer lacks strict flux correction. The mean inlet–outlet mass flow gap was 0.0108% for predictive growth. This study covers one confined, periodic wake. All speed ratios refer to this project's CPU solver. We have no hardware timing for FEATFLOW or laboratory measurements.

## Run it

Use **Runtime → Run all** in the [standalone notebook](notebooks/ActiveWake_Cylinder.ipynb). For local runs use Python 3.10+ and a C++17 compiler on Linux or macOS. The native kernel builds in a temporary directory on first use. The cylinder experiment needs NumPy, SciPy and Matplotlib. It generates the flow locally.

```bash
git clone https://github.com/TaeYoon425/active-wake.git
cd active-wake
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
active-wake-cylinder --out runs/cylinder --repeats 3
python scripts/audit_cylinder.py runs/cylinder
python scripts/ablate.py runs/cylinder
python scripts/cylinder_report.py runs/cylinder
```

Open `runs/cylinder/viewer.html` offline to play all 100 intervals. The slider shows the cells, probes, prediction and simulated value. Run the ablation on the machine that produced the arrays so its replay uses the same compiler and floating-point behavior.

For a quick installation check, use `--d 10 --spin 500 --repeats 1` with a fresh output path. Reproduce the finer reference check with `--reference-d 80 --repeats 1`. Vary `--budget` from 12 to 48 tiles. A full application run can also skip the reference and all comparators.

```python
from wake.cylinder import prelude, run

start = prelude(d=20)
trial = run(start, mode="raw", d=20, frames=200, budget=24)
print(trial.elapsed, trial.updates)
print(trial.maps.shape)  # 100 decisions, 6 rows, 12 columns
print(trial.forces[-1])  # drag and lift coefficients
```

The output keys are `raw` for predictive growth, `world` for predictive front, `reactive` for reactive front and `fixed` for fixed front. See [the methods](METHOD_V3.md) for the equations and validation window.

### Colab CLI and optional data check

```bash
colab sessions
python3 scripts/colab_run.py --cylinder --output runs/colab -- --repeats 3
python scripts/audit_cylinder.py runs/colab
python scripts/dfg_check.py runs/colab
python scripts/cylinder_report.py runs/colab
```

The CLI runner sends source, tests and configuration to a fresh CPU session. It downloads the results and closes that session. The DFG check downloads and verifies the official ZIP. For offline validation, supply `--reference path/to/20141124_dfg_bench2_official.zip`. Git contains summary tables, masks, timing rounds, plots and hashes. The audit reads the full numerical arrays generated by a run.

### Tests and earlier studies

```bash
python -m unittest discover -s tests -p 'test_channel.py' -v
python -m pip install -e '.[benchmark]'
python -m unittest discover -s tests -v
python scripts/build_v3_notebook.py
```

[GRU sensing study](V1.md) · [Phase inference and periodic spectral solver](V2.md) · [Third-party data and dependencies](THIRD_PARTY.md) · [License](LICENSE)
