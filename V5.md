# Active Wake

**An online model predicts the next velocity field and steers a fine grid in a two-dimensional cylinder wake.** The solver integrates every lattice step, even when the inlet changes unpredictably. It learns from its own observations during the run.

[Open in Colab](https://colab.research.google.com/github/TaeYoon425/active-wake/blob/main/notebooks/ActiveWake_Online.ipynb) · [Numerical method](METHOD_V5.md) · [Evaluation protocol](PROTOCOL_V5.md) · [Benchmark records](benchmarks/v5) · [Apache-2.0](LICENSE)

![A predicted wake, the computed field with active tiles, and the residual for the same instant](benchmarks/v5/prediction.png)

## How much faster at equal accuracy?

Version 0.5 matched or improved **all four errors in two of five primary cases**. Including online training, the new solver was **1.11× faster at Re 60** and **1.07× faster at Re 80** on an ARM Mac. A Colab CPU repeated the same Re 80 trajectory at **1.51×**. Adding initial flow development to both sides reduced those ratios to 1.04×, 1.02× and 1.14×. In [two additional random tests](#two-additional-tests-with-new-random-inlets), the Re 60 case passed strict comparison and the Re 80 case missed the wake limit.

We compare with the same single-threaded C++17 lattice Boltzmann solver on a uniform grid. For each primary case we choose the fastest qualifying grid among 20, 30 and 40 cells per cylinder diameter. All errors use a separate 60-cell solution. **Strict** requires every error to be no larger than its uniform counterpart. **Tolerance only** means at least one error increased while staying within the limits.

| Inlet | Grid | Uniform | Online with training | Wake error, uniform → online | Ratio | With spin-up | Accuracy |
|---|---:|---:|---:|---:|---:|---:|---|
| Re 60, ramp | 30 | 2.274 s | 2.048 s | 0.469% → 0.321% | **1.11×** | 1.04× | Strict |
| Re 80, chirp | 30 | 2.274 s | 2.129 s | 0.470% → 0.407% | **1.07×** | 1.02× | Strict |
| Re 100, gusts | 30 | 2.259 s | 1.937 s | 0.584% → 0.478% | 1.17× | 1.05× | Tolerance only |
| Re 120, random | 30 | 2.259 s | 1.966 s | 0.824% → 0.629% | 1.15× | 1.04× | Tolerance only |
| Re 150, new seed | 40 | 5.265 s | 1.993 s | 0.389% → 0.846% | 2.64× | 1.58× | Tolerance only |
| Re 80, Colab repeat | 30 | 15.576 s | 10.299 s | 0.470% → 0.407% | **1.51×** | 1.14× | Strict |

Mean drag and wake velocity each allow 1% relative error. Lift and transverse probe velocity allow absolute RMSE of 0.05 and 0.02 in normalized units. Re 100 and 120 had larger drag and probe errors than the uniform baseline. At Re 150 the 30-cell grid just missed the limit at **1.00093%** wake error. It took 2.261 s, only 1.13× the online time. The resulting switch to the 40-cell baseline explains the large 2.64× ratio. All four errors were higher than on that finer grid.

![Time ratios, cost of grid control and one-step forecast errors under different inflows](benchmarks/v5/comparison.png)

The Mac results use three shuffled rounds for six methods at each inlet. The online solver was faster than the selected uniform baseline in all 15 primary pairs. Colab ran three methods with the 30-cell comparator fixed. Timings include initialization from the developed field, all online training, prediction, grid changes, boundary transfers and field sampling. Separate compilation, reference generation, scoring and file writes are excluded. The spin-up column adds the shared measured time to generate the initial flow. Three timings describe one trajectory per inlet.

[All four errors](benchmarks/v5/mac/scores.csv) · [Mac timings](benchmarks/v5/mac/times.csv) · [Colab repeat](benchmarks/v5/colab/summary.csv) · [Setup times](benchmarks/v5/mac/manifest.json)

## Two additional tests with new random inlets

The first four inlet profiles were visible during development. We kept the Re 150 seed unused until the main study. After seeing the primary results we [specified two additional inlet traces](scripts/confirm_online.py) at the Reynolds numbers that had passed strict comparison. The solver, thresholds and predictors stayed fixed. These runs test whether the results carry to new signals at the same nominal Reynolds numbers.

| New trace | Uniform | Online | Wake error, uniform → online | Ratio | With spin-up | Accuracy |
|---|---:|---:|---:|---:|---:|---|
| Re 60, seed 26061 | 2.258 s | 2.019 s | 0.451% → 0.276% | 1.12× | 1.04× | Strict |
| Re 80, seed 26081 | 3.336 s | 1.977 s | 0.643% → 1.138% | — | — | Failed |

The new Re 80 signal exceeded the 1% wake limit. No qualified speedup is reported. Its one-step prediction error against the next simulated state was just 0.305%, while the error against the finer field was 1.187%. A small local prediction error cannot certify the accuracy of an entire simulation. The new Re 60 signal passed all four strict checks. Across the seven distinct inlet traces, three passed strict comparison and six met the common limits.

[Additional scores](benchmarks/v5/confirmation/scores.csv) · [Paired timings and forecast skill](benchmarks/v5/confirmation/summary.csv)

## What changed

The [previous study](V4.md) relied on recurrence to skip part of a periodic trajectory. This study makes **no cycle jumps**. The new [velocity model](wake/online.py) starts with zero weights. It learns a six-lag correction to linear extrapolation, sharing coefficients across 4,060 measured velocity components. The first observation is the restart field. Every future observation becomes a training target only after the physical solver reaches it.

The controller ranks tiles by the curvature of the predicted field and normally rechecks placement every three frames. A large forecast error brings the next check forward. The [new interface](wake/unsteady.cpp) predicts intermediate boundary populations from the current and previous values. This reduces interpolation work and synchronizes just one parent layer during fine substeps. The [method notes](METHOD_V5.md) cover the transfer stencil, its empirical coefficients and limitations.

**Grid control cost fell 19.0–39.4% on the Mac** relative to the earlier phase controller, even with the new model's training counted. Median online fitting took 27–30 ms per 200-frame simulation. The model uses no separate training data collection. It observes the full sampled wake and predicts both velocity components one frame ahead. It has no access to the future inlet.

| Mac case | Hold last field | Linear extrapolation | Online forecast | Online forecast vs fine grid |
|---|---:|---:|---:|---:|
| Re 60 | 5.456% | 1.607% | 0.208% | 0.342% |
| Re 80 | 6.810% | 2.198% | 0.371% | 0.508% |
| Re 100 | 8.249% | 2.948% | 0.760% | 0.807% |
| Re 120 | 8.643% | 3.264% | 1.090% | 1.131% |
| Re 150 | 10.041% | 3.960% | 1.802% | 1.768% |

The first three columns compare a prediction to the next computed field. The last also includes the accumulated flow error against the 60-cell reference. All use 120 matching frames without phase alignment. See [per-frame forecast records](benchmarks/v5/mac/forecast.csv).

### How much does prediction contribute?

The `live` control uses the same accelerated interface with the current field and no early checks. The `world` model reduced integrated wake error relative to `live` at Re 60, 80 and 100. At Re 120 and 150 the current-field rule was more accurate. For Re 60 the current-field solver also passed strict parity and took 2.024 s versus 2.048 s with prediction. At Re 80 its probe error exceeded the uniform error, while the online predictor passed all four comparisons. The speed gains reflect improvements to both the grid and its controller. These experiments cannot attribute all of the savings to prediction.

This is a short, confined 2D resolution study. A finer grid has its own discretization error. The results do not establish accuracy for long-term, turbulent or three-dimensional flows. No external solver timings or laboratory measurements enter these ratios.

## Run the solver

Open the [standalone notebook](notebooks/ActiveWake_Online.ipynb) on a Colab CPU and choose **Runtime → Run all**. The default repeats Re 80. Disable `REPLICATION` and set `CASE` to `all` for the full primary study. The notebook includes the numerical source, tests, diagnostics and a ZIP download.

For Linux or macOS, use Python 3.10+ and a C++17 compiler. The kernel builds in a temporary directory. Set one numerical thread per process for the timing comparison.

```bash
git clone https://github.com/TaeYoon425/active-wake.git
cd active-wake
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
active-wake-online --cases chirp80 --repeats 3 --out runs/example --arrays
python scripts/audit_online.py runs/example --arrays
```

To run the online solver by itself, use the Python API. The last axis holds streamwise and transverse velocity in units of nominal inlet speed.

```python
from wake.driven import CASES
from wake.live import develop, rollout, warmup

warmup()
start = develop(CASES["gust100"])
run = rollout(start, "world")
print(run.trace.seconds, run.fit_s, run.changes)
print(run.predictions.shape)  # 200 frames, 29 rows, 70 columns, 2 components
print(run.predictions[149, 14, 20], run.trace.wake[149, 14, 20])
```

## Reproduce the measurements

Use fresh output directories. The [Colab CLI](https://github.com/googlecolab/google-colab-cli) command requires authentication. The runner starts its own CPU session and stops it after downloading the results.

```bash
active-wake-online --out runs/mac --repeats 3 --arrays
python scripts/confirm_online.py --out runs/confirmation --arrays
python3 scripts/colab_run.py --online --output runs/colab -- --cases chirp80 --repeats 3 --replication
python scripts/report_online.py runs --arrays runs/mac
```

Verify the committed summaries offline. The optional benchmark dependency supports the older neural sensing tests.

```bash
for study in mac colab confirmation
do
    python scripts/audit_online.py "benchmarks/v5/$study"
done
python -m pip install -e '.[benchmark]'
python -m unittest discover -s tests -v
```

[Cycle study](V4.md) · [Cylinder and viewer](V3.md) · [Phase and spectral refinement](V2.md) · [GRU sensing](V1.md) · [Attribution](THIRD_PARTY.md) · [License](LICENSE)
