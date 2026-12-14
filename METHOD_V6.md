# Generalization study for Active Wake 0.6

## What was fixed before testing?

1. The [primary split](https://github.com/TaeYoon425/active-wake/commit/dd07dc5) specified 24 inputs, two longer independent signals and a six-case timing subset. All seven historical 0.5 inlets became development data. Uniform reference preparation was independent of model tuning.
2. The [20/40 controller and scoring code](https://github.com/TaeYoon425/active-wake/commit/d54d704) were fixed before scoring the new cases. This is the **primary** comparison.
3. Failures at Re 110 and 140 motivated a separate [resolution selection rule](https://github.com/TaeYoon425/active-wake/commit/2bf83d2) and nine new seeds. This second comparison distinguishes a replay on the original inputs from a fresh test. See the [second protocol](PROTOCOL_RESOLUTION.md).
4. The three strict Re 60 timing comparisons were [selected after scoring](https://github.com/TaeYoon425/active-wake/commit/090dfb1). A separate CPU on Colab repeated one primary input. Neither adds a new inlet realization.

Only the solver receives the prescribed inlet at physical lattice-step midpoints. Each model starts without observations or coefficients and trains while the run proceeds. There is no offline training corpus. The term *generalization* here measures performance of a fixed online learning algorithm on different inlet signals. It does not measure zero-shot transfer of weights between cases.

## From an observation to a mesh

The physical solver retains the [0.5 two-relaxation-time D2Q9 method](METHOD_V5.md). The channel is 22 diameters long and 4.1 high. The cylinder center is at (2, 2) in diameters. Nominal Reynolds number uses the reference bulk speed U. Inlet speed and the asymmetry of a parabolic profile change independently. A uniform 20-cell simulation supplies a common restart at Ut/D = 116. Every solver then integrates its own trajectory without rephasing, cycle jumps or reference corrections. A 60-cell run on the entire channel supplies the comparison. This is a numerical reference with its own discretization error.

### Online transport stencil

The model observes normalized horizontal and vertical velocities at 29 × 70 locations from x/D = 3 to 10 and y/D = 0.6 to 3.5. Each frame represents 0.1 D/U. The initial observation comes from the restart. Later observations average the computed field to 10 cells per diameter.

Let `x[t]` contain both observed components and let `d[t] = x[t] − x[t−1]`. The first six rows of the 15 × 4,060 feature matrix `H[t]` are the latest six increments. The other nine are spatial differences of these increments. For each tuple (age, dx, dy), take the value at (x−dx, y−dy) minus the local value, using that age of increment. Missing neighbors give zero difference. No wraparound is used.

| Increment age | Spatial offsets (dx, dy) in observation cells |
|---:|---|
| 0 | (1,0), (2,0), (−1,0), (0,1), (0,−1) |
| 1 | (2,0), (1,0), (3,0) |
| 2 | (3,0) |

The model holds its first observation, then extrapolates linearly during warm-up. Once six past increments and a new target are available, it uses the **previous** matrix to fit the residual of linear extrapolation. The state update is

```text
G ← 0.96 G + H[t−1] H[t−1]ᵀ
b ← 0.96 b + H[t−1] (d[t] − d[t−1])
w ← solve(G + 0.002 I, b)
prediction[t+1] ← x[t] + d[t] + H[t]ᵀ w
```

Weights are shared over space and components. A 200-frame run performs 193 coefficient updates, a 400-frame run performs 393. The physical solver advances the state. The prediction guides mesh placement. [Implementation](wake/transport.py)

### Four movable mesh boundaries

The 20-cell parent has a fixed collar covering x/D from 1.35 to 3.5 and y/D from 1 to 3. Four lanes, each half a diameter high, extend downstream from that collar. Each lane covers a contiguous prefix. This removes holes and limits the length of the interface. The nominal extension in parent cells is an empirical fit to development experiments.

```text
L = clip(round(24 (80/Re)^1.25), 8, 30)
```

Every five frames, estimate the RMS of a five-point velocity Laplacian on a 0.6 D strip near the nominal end of each lane, using the predicted field. Divide each lane's deviation from the four-lane mean by that mean plus 10⁻⁸. Clip this contrast to [−1, 1], multiply by four and round. Add that offset to L. Keep a prior endpoint if it differs by at most one parent cell. Only changed masks trigger a remap. A maximum of 40 decisions replaces the more frequent 0.5 tile search over 200 frames. [Implementation](wake/guided.py)

In the optional [resolution policy](wake/resolution.py), nominal Re ≥ 100 or duration > 200 selects a 30-cell parent and 60-cell child before integration. All other requests keep 20/40. Rescale the lane widths by 1.5 and round to the nearest parent cell. The upstream edge becomes 40/30 D. This empirical policy uses the specified Re and duration. It makes no estimate of the unknown error. Both paths retain the earlier interface correction and lack a proof of exact flux conservation at moving boundaries.

## What the measurements say

### Unseen inlet families

[The generators](wake/inlets.py) use a different seed for each condition. Random inputs have 1.6 D/U knots with speed changes up to 8.5% and skew up to 0.26. Rapid inputs use separate intervals of 0.80 and 1.05 D/U with bounds of 12% and 0.36. Bursts use a train of perturbed Gaussian events on drifting backgrounds, bounded by 14% and 0.40. The latter two families were kept out of primary development.

| Primary 20/40 group | Within limits | Strict | Pass on final 60 frames | Median wake error |
|---|---:|---:|---:|---:|
| Random | 7/8 | 1/8 | 6/8 | 0.535% |
| Rapid | 4/8 | 1/8 | 3/8 | 0.943% |
| Bursts | 7/8 | 1/8 | 6/8 | 0.573% |
| Re 60 | 6/6 | 3/6 | 6/6 | 0.301% |
| Re 80 | 6/6 | 0/6 | 5/6 | 0.546% |
| Re 110 | 4/6 | 0/6 | 4/6 | 0.606% |
| Re 140 | 2/6 | 0/6 | 0/6 | 1.033% |

All six primary failures exceeded both the wake and probe limits. The closest was rapid140b at 1.0015% wake error and 0.02091 probe RMSE. The higher resolution rule brought the 24 retrospective runs within the limits for the main window. Six reached strict parity and 23 passed the final-window check. Rapid80a still missed the final window. [Per-inlet results](benchmarks/v6/retro/summary.csv)

### Does prediction improve the simulation?

The [matched-history replay](wake/generalize.py) feeds the 0.5 temporal and 0.6 transport models exactly the same observations from the 0.6 trajectory. It verifies the latter prediction against the actual controller output, including warm-up. Each forecast is evaluated both against the next computed field and against the independent reference. The transport model improved on the temporal model for 24/24 computed targets and 23/24 fine targets. Random60b was the exception on the fine reference.

| Controller | Passed | Strict | Median wake error | 90th percentile | Median extra parent cells |
|---|---:|---:|---:|---:|---:|
| 0.5 tile growth | 17 | 4 | 0.571% | 1.265% | 2,516 |
| Fixed nominal rectangle | 18 | 4 | 0.572% | 1.219% | 800 |
| Current field, four lanes | 18 | 3 | 0.577% | 1.183% | 799 |
| Forecast, four lanes | 18 | 3 | 0.575% | 1.199% | 798 |

The area column excludes the common collar and measures the median across cases of time-averaged covered parent cells. The forecast-guided controller lowered wake error relative to 0.5 on 16 of 24 cases, relative to the fixed front on 16 and relative to the current-field front on only **six**. The three lane-based methods passed the same number of cases. The study supports the one-step forecast improvement. It provides limited evidence that feeding the forecast to this grid rule improves accumulated error over current-field control. [All diagnostics](benchmarks/v6/held/scores.csv)

A separate development result illustrates why the distinction matters. On the historical Re 80 failure, 0.5 gave 1.138% wake error, the fixed rectangle 0.405%, the current-field front 0.411% and the forecast front 0.392%. Much of the gain came from geometry. On the historical chirp, 0.6 lost strict parity. [Development scores](benchmarks/v6/development/scores.csv)

### Fresh resolution confirmation

Each row uses one new signal. Paired comparisons reuse the same initial state, inlet and fine reference. The three Re 70 trajectories are identical on the two paths since the policy selected the original parent. All six runs at higher Re reduced wake error.

| Signal | 20/40 wake error | Selected grid | Selected wake error | Result |
|---|---:|---|---:|---|
| Random 70 | 0.391% | 20/40 | 0.391% | Within limits |
| Random 100 | 0.437% | 30/60 | 0.187% | Strict |
| Random 130 | 1.060% | 30/60 | 0.678% | Within limits |
| Rapid 70 | 0.547% | 20/40 | 0.547% | Within limits |
| Rapid 100 | 0.530% | 30/60 | 0.300% | Strict |
| Rapid 130 | 0.750% | 30/60 | 0.619% | Within limits |
| Bursts 70 | 0.596% | 20/40 | 0.596% | Within limits |
| Bursts 100 | 0.605% | 30/60 | 0.294% | Strict |
| Bursts 130 | 0.661% | 30/60 | 0.420% | Within limits |

The 20/40 path passed 8/9 with zero strict passes. With resolution selection, all nine passed both the main and final windows and three met strict parity. The one measured strict case in this set, rapid100, was slower than the uniform comparator. The two other strict cases have no timing claim. [Scores](benchmarks/v6/fresh/scores.csv) · [Timing rounds](benchmarks/v6/fresh/times.csv)

### Long runs and interpretation

Long runs score 320 frames after the initial 80 and separately the last 120. At Re 80, wake errors for 0.5, 20/40 and selected 30/60 were 1.229%, 0.568% and 0.495%. At Re 140 they were 1.680%, 1.580% and 1.115%. The late-window error for selected 30/60 at Re 140 reached 1.604%. A single final-window failure can matter even when a longer average is acceptable. [Long results](benchmarks/v6/stress/summary.csv) · [Resolution replay](benchmarks/v6/retro/summary.csv)

Changing the family and the seed also changes the state at restart. No comparisons across two different inlets should be interpreted as isolating a single physical cause. The sample counts are too small to infer a universal pass probability. All inputs use the same geometry, nominal Mach scaling, initial grid and boundary formulation. No experimental or 3D validation was performed.

## Cost and scoring

Errors use frames 81–200 in standard runs. Velocity error is the square root of summed squared errors divided by summed squared reference velocities over both components, all crop sites and all scored frames. Mean drag uses absolute relative error in the time mean. Lift and transverse velocity at (5D, 2D) use unshifted absolute RMSE. Boundary values change at the physical midpoints of each grid's own time steps.

Uniform 30 passed 20/24 and uniform 40 passed 24/24 in the primary suite. The comparator is chosen by ascending resolution. Its speed relative to every other grid was not re-ranked in every case. A lower time is relevant only after the accuracy check. The primary timed runs compare uniform, 0.5 and 0.6 with three cyclic permutations of a random order. The confirmation times three rapid traces, with two methods at Re 70 and three otherwise. Timings include model setup, all online fits, mesh control, solver initialization from the shared state, physical steps and diagnostic sampling. Reference generation, compilation, score calculations, compression and file I/O are excluded. Compilation and short kernel warm-ups precede timing. The from-rest column includes a separately measured common flow development.

Restricting the mesh reduced cell work. Grid control itself, including fitting, cost a median 119 ms across the six case medians on the Mac, compared with 111 ms for 0.5. On the Colab repeat it fell from 238 ms to 207 ms. Fitting 15 coefficients costs more than the earlier six. The end-to-end improvements on the smaller grid should not be attributed to cheaper learning. The [README](README.md#speed-including-all-training) lists speed ratios and the counterexamples.

## Replication

Install the package and set the thread environment as shown in the [README](README.md#run-a-simulation). Use the same CPU/compiler for cache reuse. The reference cache checks the source, forcing trace, initial state and output hashes. Accuracy-only jobs may share a machine. Run timed jobs alone. The benchmark creates the target directories and refuses to overwrite a nonempty one.

```bash
python -m wake.standards --directory runs/standards --workers 3
for group in development held stress timed
do
    active-wake-generalize --group "$group" --out "runs/$group" --cache runs/standards --arrays
done
active-wake-generalize --cases random60a rapid60b bursts60b --out runs/conditional --cache runs/standards --arrays --repeats 3
python -m wake.check_resolution --out runs/fresh --arrays
python -m wake.check_resolution --out runs/retro --previous runs --arrays
python scripts/audit_generalization.py runs/{development,held,stress,timed,conditional} --arrays
python scripts/audit_resolution.py runs/{fresh,retro} --arrays --previous runs
python scripts/report_generalization.py runs --arrays runs/held
python scripts/export_inspector.py runs/held runs/stress runs/fresh --out runs/inspector.html
```

The standalone inspector opens locally in a browser. It shows the transverse velocity, moving boundary, a toggle for predicted velocity or pointwise vector error, and the entire per-frame error series. Images use one sample every five frames, quantized to 8 bits for viewing. CSV and NPZ records keep the numerical data. The public repository includes per-frame error energies, masks, scores, source hashes and timing rows. Regenerate dense arrays with `--arrays`. These arrays contain sampled velocity fields. They omit full lattice populations.
