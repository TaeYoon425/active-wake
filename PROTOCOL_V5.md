# Measuring prediction and grid cost in aperiodically driven wakes

## Primary question

Can a causal next-state model steer a fine patch while beating the fastest qualifying uniform run **including the entire cost of learning**? Keep the geometry, time units, restart convention and [four error limits](PROTOCOL_V4.md) from 0.4. Require both those limits and no increase in any of the four individual errors for a strict speedup. Separately report the weaker comparison at shared tolerances. A speedup requires a time ratio above one. Publish failures.

## Cases and reporting window

| Case | Nominal Re | Forcing |
|---|---:|---|
| ramp60 | 60 | Smooth acceleration and deceleration |
| chirp80 | 80 | Frequency sweep |
| gust100 | 100 | Isolated positive and negative pulses |
| random120 | 120 | Independent, smoothly interpolated random speed and skew, seed 721 |
| random150 | 150 | Additional random forcing with a new seed, 1597 |

Use the same deterministic inlet trace for every grid at one condition. Generate the shared coarse initial field at dimensionless time 116. Restart every simulation from that field at its own resolution. Integrate 200 frames including the restart transient and compare the last 120 frames without shifting in time. Disallow cycle reuse, skipped lattice steps and inference from the future inlet or fine reference. Each case is a single flow realization.

## Comparisons

- Use a separate 60-cell-per-diameter reference. For each case, compare uniform grids with 20, 30 and 40 cells per diameter. Use the fastest passing median for both comparisons.
- An earlier phase policy supplies a control-cost baseline on the same forcing. Compare the new spatial controller with a version using only the current field. Record decision, regrid, training and total times. Include any model-specific data collection and initialization in candidate totals. Charge each run from scratch. Separately report the shared physical spin-up. Exclude compilation, reference computation, file writes and scoring.
- Start the online predictor with no fitted weights or stored observations. Fit only from the prefix available before each prediction. Compare one-step forecasts of both velocity components on the diagnostic grid to the subsequent computed state. Compare against holding the last state and linear extrapolation on the same input. Also measure forecasts against the fine solution to expose accumulated solver error.
- Use a single CPU thread, warm each method, shuffle order and repeat the timed study at least three times per method. Keep all timings, frame errors, grid decisions and source hashes. Require repeatable numerical trajectories. Timings are paired by round. They do not measure variability between flow realizations.

The primary operating point is fixed before the reported timing rounds. Development may use earlier tests and the first four inlet profiles. Reserve the final seed for the locked experiment. Report exploratory follow-ups separately.

## Follow-up after the primary study

The primary results met strict parity on the ramp at Re 60 and the chirp at Re 80. To test whether this carries to unrelated signals, use the locked solver from commit a4bf712 and the same benchmark from 1f777a2. Change only the two inlet traces to the random speed and skew generator with seeds 26061 and 26081, respectively. Run all six methods and three shuffled rounds per case against fresh 60-cell references. Keep the two follow-ups separate and report both outcomes. No controller, solver or threshold changes are allowed for these two runs.
