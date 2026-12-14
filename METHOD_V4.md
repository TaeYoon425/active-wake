# Active Wake 0.4 numerical method

[Results](README.md) · [Evaluation plan](PROTOCOL_V4.md) · [Geometry and interface equations](METHOD_V3.md) · [Controller](wake/regimes.py) · [Cycle reuse](wake/recurrence.py)

## Flow and common restart

The 2D channel measures $22D \times 4.1D$. A no-slip circular cylinder of diameter $D$ is centered at $(2D,2D)$. Let $U$ be the time-averaged bulk inlet speed, $t^*=Ut/D$ and $\eta=y/H$. With skew $s$, amplitude $a$ and frequency $f$, the inlet is

$$
u_{\rm in}/U = 6\eta(1-\eta)\,[1+s(2\eta-1)]\,[1+a\sin(2\pi f t^*)].
$$

The sinusoid is evaluated at lattice step midpoints using the absolute physical clock, including across a restart. The mean lattice speed is 0.05. For $d$ cells per diameter use $\tau_+ = 0.5+3(0.05)d/\mathrm{Re}$ and $\tau_- = 1$ in the two-relaxation-time D2Q9 kernel. One frame spans $0.1D/U$ or $2d$ lattice steps. Fine cells take two steps per coarse step.

For each condition, integrate on the 20-cell grid for 1,000 frames, then collect 160 past fields. Fit the model separately for each run configuration. Start all candidates and the 60-cell reference from the same macroscopic state interpolated to each grid, with populations reset to equilibrium. The [primary cases](PROTOCOL_V4.md) restart at $t^*=116$. The mixed inlet restarts at 146 and the later check at 186. Each scoring window uses only the last 120 of 200 output frames. Training ends before the restart. The finer solution is used for scoring only.

## Spatial refinement

1. If the historical standard deviation of $v/U$ at $(5D,2D)$ is below 0.01, retain the uniform 20-cell grid. The steady Re 20 trajectory followed this branch.
2. Otherwise, update the [phase model](METHOD_V3.md#a-forecast-that-changes-the-next-integration-step) every two frames. Two selected readings supplement the recent probe history. The forecast $F_i$ predicts short-wave activity two frames ahead on 72 possible tiles. Grid selection also uses the simulated coarse field.
3. Let $A_i$ be the windowed high-frequency vorticity norm on tile $i$, and $L_i=A_i+\max(A_i-A_{i,\mathrm{prev}},0)$. Use $L_i=A_i$ at the first decision. With phase fit RMSE $e$, use $w=0.75/(1+(e/0.25)^2)$ and $P_i=wF_i+(1-w)L_i$. A larger fitting error gives the current field more influence.
4. Keep a 20-tile patch around the cylinder. Add face-connected tiles in descending priority along the available boundary. Existing tiles get an 8% ranking bonus. Stop after at least 16 new selections once their unweighted scores cover the target fraction of total $P$, or at 36 tiles. The cap can prevent reaching the target. Each tile is $0.5D$ square. The fraction describes predicted activity, not channel area.
5. Interpolate newly covered populations and restrict the fine solution back to its parent. Keep the [original two-way transfer](METHOD_V3.md#two-way-numerical-coupling). The fine buffer ends at $10D$ instead of $22D$. This reduces its nominal width by 54.5%. Peak memory also includes other arrays. Skip redundant coarse collisions in patch interiors, retain one rim layer for streaming and synchronize two layers at the interface. Synchronize the entire covered area on export and regridding. [Tests](tests/test_regimes.py) compare this layout with full storage under changing masks.

The default coverage target is 0.70. The `fixed24` comparison uses a moving 24-tile budget in unsteady flows. It retains the earlier weighting and full storage. At Re 20 it uses a fixed spatial average. For the mixed-inlet follow-up, a user can select the larger target explicitly.

```python
from wake.regimes import CONDITIONS, PredictiveGrid, prepare, solve

start = prepare(CONDITIONS["mixed120"], spin=1700)
trial = solve(start, 20, PredictiveGrid(start, fraction=0.80))
print(trial.seconds, trial.masks.sum(axis=(1, 2)).mean())
```

## Optional time approximation

The [additional experiment](scripts/cycle_study.py) evaluates a single jump under constant forcing. The default sweep always integrates the full interval. In the optional mode a time-dependent inlet or nearly stationary history disables jumps. Otherwise the algorithm checks for recurrence after 112, 124 and 144 frames.

- Fit a continuous period between 26 and 43 frames by minimizing the mean squared discrepancy of the most recent 36 lift and downstream probe samples with their cubic-spline lagged values. Reject solutions near the search boundaries or with joint RMSE above 0.008.
- Independently compare both components of the last 32 wake fields with their lagged values. Reject a relative L2 mismatch above 0.0045. All comparisons use the computed prefix.
- If accepted, advance the reporting clock by up to two periods rounded to lattice steps, leaving roughly ten or more frames for integration. Assume the current populations recur after that duration. Reconstruct complete missing diagnostic bins by four-point cubic interpolation of prior data. For a fractional bin, combine the last part of the saved force samples with new lattice steps. Resume integration from the retained state. If no check passes, integrate every step.

This approximation may miss intermittent changes during a skipped cycle. It provides neither a fresh field at every lattice step nor a conservation guarantee over the skipped interval. The local grid transfer itself lacks a strict flux correction. The checks do not bound future error. The [logs](benchmarks/v4/cycles/scores.csv) record the jump position, period, mismatch, omitted steps and complete bins reconstructed, including any within the scoring interval.

## How to read the measurements

The [evaluation plan](PROTOCOL_V4.md) defines four limits. Average both velocity components onto a 10-cell-per-diameter grid over $3<x/D<10$ and $0.6<y/D<3.5$. Accumulate squared errors and reference energy over all 120 frames before taking their ratio and square root. Compute relative error of mean drag, absolute RMSE of bin-averaged lift and RMSE of $v/U$ at $(5D,2D)$. No time shifts are fitted for scoring. The strict comparison requires all four errors to be no larger than the passing uniform baseline's errors.

Each primary case warms the methods, shuffles their order for three timed rounds and checks that output hashes agree across repeats. The timer includes initialization, stepping, observations, controller decisions, interpolation, restriction and in-memory diagnostics. The cycle timer includes period detection, interpolation and resumption. Use the ratio of median times for the main comparison. The paired ranges divide times within rounds. Repeated timings cover one deterministic trajectory and cannot quantify variation across initial states.

The primary comparison selects the fastest passing grid from 20, 30 and 40. Follow-ups use the passing 30-cell grid identified in the original comparisons and rerun it alongside the candidates. For the local model, divide uniform time by the sum of candidate time, fit time and optionally the cost of collecting the preceding 160 fields. The last estimate charges the entire collection interval to the local solver even though the common restart uses that trajectory. Shared spin-up and offline reference costs are separate. The optional uniform cycle comparison uses the same prelude and eligibility decision but requires no phase forecast.

## What the comparison can establish

The seven primary cases were visible during development. Re 120 combined an opposite skew of −0.25 with amplitude 0.06 and frequency 0.10 on a separate Colab CPU. The 80% policy was chosen after observing its failure at 70%. The later check uses a new window of the same physical condition. The cycle experiment is also exploratory. Both follow-ups reuse the original accuracy thresholds.

For a separate numerical check, the [TU Dortmund DFG 2D-1 benchmark](https://wwwold.mathematik.tu-dortmund.de/~featflow/en/benchmarks/cfdbenchmarking/flow/dfg_benchmark1_re20.html) reports drag 5.579535 and lift 0.010619. The steady Re 20 base trajectory averaged 5.624489 and 0.009931. The differences are 0.806% in drag and 0.000688 in lift, or about 6.48% of a small lift coefficient. The project limits use the internal 60-cell solution. See also the [earlier Re 100 force comparison](V3.md#independent-numerical-check).

The outlet is an approximation to the benchmark outflow. A finite-resolution reference and a limited observation region cannot resolve wall or subcell errors everywhere. All timing ratios compare methods within one CPU implementation and one machine per experiment. There are no experimental flow measurements or external solver timings in this study.

## Reproduction records

Each directory under [benchmarks/v4](benchmarks/v4) includes a manifest with source and result hashes, `times.csv` for all rounds, `samples.csv` for per-frame diagnostics, `scores.csv` for all methods and `summary.csv` for comparisons. The direct studies also include `masks.csv`. The [audit](scripts/audit_sweep.py) recomputes the scores from the diagnostic records, which store squared field differences and reference energies. Full velocity arrays can be regenerated with `--arrays` for the primary and cycle studies. Run the exact source revision associated with each manifest for checksum checks. Native compilation and floating-point behavior can vary across CPUs.
