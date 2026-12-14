# Active Wake

**An experimental CFD solver for two-dimensional cylinder wakes.** A phase model selects two new velocity readings, forecasts where the wake will develop small scales and steers a moving fine grid. A separate, optional algorithm reuses part of a recently observed shedding cycle.

[Open in Colab](https://colab.research.google.com/github/TaeYoon425/active-wake/blob/main/notebooks/ActiveWake_Sweep.ipynb) · [Method](METHOD_V4.md) · [Test protocol](PROTOCOL_V4.md) · [Results and logs](benchmarks/v4) · [Apache-2.0](LICENSE)

## Can it match uniform CFD and run faster?

In version 0.4, local refinement met four error limits in **all seven primary cases**. It took 9–17% longer than the fastest qualifying uniform grid in the six unsteady cases on an ARM Mac. At Re 20 it selected the same base grid and produced identical diagnostics.

Adding cycle reuse gave **1.36–1.45×** the throughput of direct uniform integration in five developed wakes with constant inlet profiles. All five met the same limits. **No accelerated run matched or improved every individual error of the uniform solver.** The time saving comes mainly from reusing cycles. Applying that shortcut to the uniform solver was faster in four of five cases.

![Wake errors for direct integration and speed ratios for direct and cycle methods at each inlet](benchmarks/v4/comparison.png)

### Direct integration

Each comparison uses the same single-threaded C++17 D2Q9 lattice Boltzmann kernel, initial field and physical time window. Uniform grids have 20, 30 or 40 cells per diameter. We select the fastest one meeting all four limits against a separate 60-cell solution. Wake velocity and mean drag each allow 1% relative error. Lift and downstream transverse velocity allow absolute RMSE of 0.05 and 0.02 in normalized units. [All four errors](benchmarks/v4/mac/scores.csv) are evaluated at matching times without phase adjustment.

| Inlet | Uniform grid | Uniform wake error | Local wake error | Uniform time | Local time | Uniform / local |
|---|---:|---:|---:|---:|---:|---:|
| Re 20 | 20 | 0.157% | 0.157% | 0.716 s | 0.715 s | 1.00× |
| Re 60 | 30 | 0.416% | 0.348% | 2.257 s | 2.487 s | 0.91× |
| Re 80 | 30 | 0.475% | 0.691% | 2.243 s | 2.526 s | 0.89× |
| Re 100 | 30 | 0.571% | 0.492% | 2.242 s | 2.447 s | 0.92× |
| Re 150 | 30 | 0.823% | 0.622% | 2.233 s | 2.607 s | 0.86× |
| Re 100, skewed | 30 | 0.553% | 0.500% | 2.226 s | 2.420 s | 0.92× |
| Re 100, pulsating | 30 | 0.544% | 0.521% | 2.222 s | 2.419 s | 0.92× |

The new controller varies the tile count according to predicted activity. At Re 60 and 80 this reduced wake error from **1.080% to 0.348%** and **1.608% to 0.691%** relative to the earlier 24-tile policy. The larger fine area costs time. The [previous Re 100 study](V3.md) used a different CPU and policy.

### Reusing cycles

This follow-up experiment reran the uniform baseline alongside three variants on the same machine. The local solver reconstructed 63–71 of 200 output intervals using past observations and resumed numerical integration. The uniform variant used the same recurrence tests. Skipped intervals have **no new lattice steps**. Use direct integration when every step must be computed.

| Inlet | Uniform time | Local + reuse | Wake error with local + reuse | Local + reuse speedup | Including history and fit | Uniform + reuse speedup |
|---|---:|---:|---:|---:|---:|---:|
| Re 60 | 2.234 s | 1.566 s | 0.442% | 1.43× | 1.04× | 1.55× |
| Re 80 | 2.258 s | 1.637 s | 0.761% | 1.38× | 1.01× | 1.53× |
| Re 100 | 2.224 s | 1.641 s | 0.574% | 1.36× | 0.99× | 1.48× |
| Re 150 | 2.928 s | 2.039 s | 0.695% | 1.44× | 1.10× | 1.41× |
| Re 100, skewed | 2.768 s | 1.912 s | 0.577% | 1.45× | 1.02× | 1.77× |

Ratios divide median uniform time by median candidate time across three shuffled rounds. Local reuse won 14 of 15 paired runs. Re 150 had substantial timing variation, with paired ratios of 0.95–1.44×. Adding only model fitting gives **1.29–1.39×** across the five cases. Charging all coarse history collection and fitting to one local run gives **0.99–1.10×**. All comparisons exclude common spin-up, compilation, reference generation, scoring and disk writes. [Timings](benchmarks/v4/cycles/times.csv) · [Accuracy and jump lengths](benchmarks/v4/cycles/scores.csv) · [Setup costs](benchmarks/v4/cycles/manifest.json)

### A mixed inlet exposed a failure

At Re 120 with simultaneous skew and pulsation, the default policy took 12.07 s versus 17.44 s on a Colab CPU. Its 1.073% wake error exceeded the 1% limit, so the [original test](benchmarks/v4/colab/scores.csv) has **no qualifying speedup**.

We then raised the activity target from 70% to 80% on the Mac. On a later, non-overlapping window at the same inlet, the wake error fell from 1.207% to 0.603%. The uniform solver achieved 0.730%. The revised policy passed all four limits but took 2.760 s versus 2.371 s, or **0.86×**. This [follow-up](benchmarks/v4/mixed/scores.csv) keeps the original failure visible. The 80% target is optional. Cycle reuse is disabled for pulsating inlets.

These are resolution comparisons for a confined two-dimensional simulation. The finer solution has discretization error. The results do not establish accuracy for turbulent 3D flows or relative speed against another CFD package. See [external checks and limitations](METHOD_V4.md#what-the-comparison-can-establish).

## Run a case

The [standalone notebook](notebooks/ActiveWake_Sweep.ipynb) includes source and tests. Select **Runtime → Run all** on a Colab CPU. The default case is Re 100. Set `CASE` to `all` for the primary sweep. Enable `CYCLE_STUDY` or `MIXED_RETEST` for the follow-ups.

On macOS or Linux use Python 3.10+ and a C++17 compiler. The kernel compiles in a temporary directory on first use.

```bash
git clone https://github.com/TaeYoon425/active-wake.git
cd active-wake
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
active-wake-sweep --cases re100 --out runs/example --reference-cache runs/ref --repeats 3
python scripts/audit_sweep.py runs/example
```

For just the candidate solver, without generating reference solutions or running the benchmark, use the Python API.

```python
from wake.regimes import CONDITIONS, adaptive, prepare, solve
from wake.recurrence import accelerated

start = prepare(CONDITIONS["re100"])
direct = solve(start, 20, adaptive(start))
hybrid, jump = accelerated(start, local=True)
print(direct.seconds, hybrid.seconds, jump)
```

## Reproduce the studies

Use a new output directory per experiment. The reference cache can be shared between runs on the same build and machine. Add `--arrays` to the direct or cycle command to retain full diagnostic arrays. Use a fresh cache if you change the kernel.

```bash
active-wake-sweep --out runs/mac --reference-cache runs/ref --repeats 3
python scripts/cycle_study.py --out runs/cycles --reference-cache runs/ref
python scripts/mixed_inlet.py --out runs/mixed --reference-cache runs/ref
```

For the additional CPU test, use the [Colab CLI](https://github.com/googlecolab/google-colab-cli) with an authenticated account. The runner creates a session, uploads the source and tests, downloads the results and stops the session.

```bash
python3 scripts/colab_run.py --sweep --output runs/colab -- --cases mixed120 --spin 1300 --repeats 3
python scripts/report_sweep.py runs
```

The archived logs can also be checked offline. This recomputes the four scores, verifies source and data hashes, and checks timing and acceptance decisions. The extra test dependency supports the older neural sensing experiments.

```bash
for study in mac colab cycles mixed
do
    python scripts/audit_sweep.py "benchmarks/v4/$study"
done
python scripts/report_sweep.py
python -m pip install -e '.[benchmark]'
python -m unittest discover -s tests -v
```

[Re 100 grid viewer and analysis](V3.md) · [Phase inference and spectral refinement](V2.md) · [GRU sensing](V1.md) · [Attribution](THIRD_PARTY.md) · [License](LICENSE)
