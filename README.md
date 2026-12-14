# Active Wake

**Active Wake predicts where to refine a two-dimensional cylinder wake.** A small online model learns how velocity changes move across the wake. The flow solver still advances every lattice step. The model moves the edges of the fine mesh, with an optional higher resolution for stronger or longer runs.

[Open in Colab](https://colab.research.google.com/github/TaeYoon425/active-wake/blob/main/notebooks/ActiveWake_Generalization.ipynb) · [Method](METHOD_V6.md) · [Primary protocol](PROTOCOL_V6.md) · [Resolution protocol](PROTOCOL_RESOLUTION.md) · [Measurements](benchmarks/v6) · [Apache-2.0](LICENSE)

![Predicted, computed and reference transverse velocity at Re 80. The black line marks the moving mesh boundary.](benchmarks/v6/wake.png)

## How well does the model generalize?

**Prediction improved on all 24 unseen inputs.** On identical observation histories, the median one-step velocity error fell from 0.601% to 0.217%. Against the next fine-grid field it fell from 0.958% to 0.609%, improving on 23 inputs. Better forecasts were less reliable as a guide to accumulated simulation error.

We test a 2D channel with a circular cylinder. All solvers share the same C++17 lattice Boltzmann kernel, inlet and restart. We compute errors against an independent uniform solution with 60 cells per diameter. **Within limits** requires wake velocity and mean drag errors at most 1%, lift RMSE at most 0.05 and transverse probe RMSE at most 0.02. **Strict parity** also requires every error to be no larger than on the coarsest passing uniform grid among 20, 30 and 40 cells per diameter.

| Evaluation | Mesh policy | Within limits | Strict parity | Median wake error |
|---|---|---:|---:|---:|
| 24 unseen inputs | Version 0.5 | 17/24 | 4/24 | 0.571% |
| Same 24 inputs | Version 0.6 with 20/40 cells per diameter | 18/24 | 3/24 | 0.575% |
| Retrospective replay of those 24 | Resolution selection | 24/24 | 6/24 | 0.471% |
| Nine fresh inputs | 20/40 throughout | 8/9 | 0/9 | 0.596% |
| Same nine fresh inputs | Resolution selection | **9/9** | **3/9** | **0.420%** |

The first study used two independent seeds at each combination of Re 60, 80, 110 and 140 with three inlet families. All six failures of the 20/40 controller were at Re 110 or 140. **After seeing these results** we introduced a rule that selects 30/60 for Re ≥ 100 or more than 200 frames. The replay on those inputs measures the effect of changing resolution. The independent test of the rule uses nine different signals at Re 70, 100 and 130.

For a separate 400-frame stress test, the rule passed at Re 80. At Re 140 the wake error fell from 1.580% to 1.115%, still above the limit. This study covers prescribed inlet changes in one confined geometry. It establishes no accuracy guarantee for long runs, turbulence, other geometries or other CFD codes.

[24-case results](benchmarks/v6/held/summary.csv) · [Grouped comparisons](benchmarks/v6/groups.csv) · [Long runs](benchmarks/v6/stress/summary.csv) · [Retrospective replay](benchmarks/v6/retro/summary.csv) · [Nine new cases](benchmarks/v6/fresh/summary.csv)

![Pairwise wake error before resolution selection. Red markers indicate failures on at least one diagnostic.](benchmarks/v6/accuracy.png)

## Speed including all training

Each timed method starts from a shared flow state with a cold model. We charge initialization, observations, online learning, prediction, grid changes, transfers, integration and output sampling. The table gives medians of three single-threaded CPU rounds. Ratios divide uniform time by candidate time. The last time ratio adds the measured common spin-up to both. A ratio below 1 means the candidate took longer. A dash suppresses a failed comparison.

| Preselected inlet | Uniform | 0.6 | Ratio | With spin-up | Accuracy |
|---|---:|---:|---:|---:|---|
| Random 80 A | 2.266 s | 1.496 s | 1.51× | 1.15× | Within limits |
| Random 140 A | 2.270 s | 1.410 s | — | — | Failed |
| Rapid 60 A | 2.249 s | 1.535 s | 1.47× | 1.12× | Within limits |
| Rapid 110 A | 2.347 s | 1.530 s | — | — | Failed |
| Bursts 80 A | 2.292 s | 1.514 s | 1.51× | 1.15× | Within limits |
| Bursts 140 A | 2.381 s | 1.758 s | 1.35× | 1.10× | Within limits |
| Random 80 A on Colab | 18.115 s | 8.452 s | 2.14× | 1.25× | Within limits |

All rows above use 20/40 against uniform 30. None reached strict parity. We subsequently timed **all three strict passes** from the 24-case study. Those three Re 60 cases each ran at about **1.48×**, or **1.14×** with spin-up. They were selected after scoring. The Colab repeat uses the same input as the first row.

### Fresh rapid inputs with resolution selection

| Re | Grid pair | Uniform | Selected | Ratio | With spin-up | Accuracy |
|---:|---|---:|---:|---:|---:|---|
| 70 | 20/40 | 3.016 s | 1.579 s | 1.91× | 1.27× | Within limits |
| 100 | 30/60 | 2.249 s | 4.086 s | **0.55×** | 0.76× | Strict |
| 130 | 30/60 | 5.198 s | 3.994 s | 1.30× | 1.16× | Within limits |

At Re 100, meeting strict parity took 82% longer than uniform 30. At Re 130, uniform 30 failed, so the comparator was uniform 40. Re 70 uniform times varied from 2.261 to 3.512 seconds. These are small, machine-specific timing samples.

[Primary timings](benchmarks/v6/timed/times.csv) · [Re 60 conditional timings](benchmarks/v6/conditional/summary.csv) · [Colab](benchmarks/v6/colab/summary.csv) · [Fresh timings](benchmarks/v6/fresh/times.csv)

## Run a simulation

Use Python 3.10 or newer, a C++17 compiler and a CPU. From the repository root, install the package and set single-threaded numerical libraries for reproducible timing.

```bash
python -m pip install -e .
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
```

```python
from wake.inlets import HELD
from wake.live import develop, warmup
from wake.resolution import parent_resolution, resolve

warmup()
start = develop(HELD["rapid110a"])
run = resolve(start, frames=200)
print(parent_resolution(start.case.reynolds, 200))  # 30
print(run.predictions.shape)  # 200 x 29 x 70 x 2
print(run.trace.seconds, run.fit_s, run.changes)
```

Use `wake.guided.integrate(start)` to force 20/40. Both models learn from the observed wake without access to future inlet samples. The [forecast study](METHOD_V6.md) describes the data consumed, the geometry and the no-forecast controls.

![One-step errors on matched histories against the next computed state and the finer solution](benchmarks/v6/forecast.png)

## Reproduce and audit

Use fresh output directories. Select `REPEATS = 0` in the notebook for an accuracy-only check. The CLI can reproduce a single case, the nine resolution checks or the full validation.

```bash
active-wake-generalize --cases random80a --out runs/example --arrays --repeats 3
python scripts/audit_generalization.py runs/example --arrays
python -m wake.check_resolution --out runs/fresh --arrays
python scripts/audit_resolution.py runs/fresh --arrays
python3 scripts/colab_run.py --generalize --output runs/colab -- --cases random80a --repeats 3
```

Verify the published records without running CFD. The full test suite includes older neural sensing tests that use the benchmark extra.

```bash
python scripts/audit_generalization.py benchmarks/v6/{development,held,stress,timed,conditional,colab}
python scripts/audit_resolution.py benchmarks/v6/{fresh,retro} --previous benchmarks/v6
python -m pip install -e '.[benchmark]'
python -m unittest discover -s tests -v
```

[Full replication and offline viewer](METHOD_V6.md#replication) · [Version 0.5](V5.md) · [Cycle study](V4.md) · [Cylinder viewer](V3.md) · [Phase and spectral refinement](V2.md) · [GRU sensing](V1.md) · [Attribution](THIRD_PARTY.md)
