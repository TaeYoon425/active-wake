# V0.4 evaluation plan

## Scope fixed before running the sweep

Use the 2D channel from [the cylinder experiment](METHOD_V3.md). Compare a single moving-grid policy to uniform 20, 30 and 40 cells per diameter with the same solver, boundary data and physical time step scaling. Use uniform 60 as the scoring reference. Every run at one condition restarts from the same coarse macroscopic field.

| Case | Reynolds number based on mean inlet speed | Inlet |
|---|---:|---|
| re20 | 20 | Parabolic |
| re60 | 60 | Parabolic |
| re80 | 80 | Parabolic |
| re100 | 100 | Parabolic |
| re150 | 150 | Parabolic |
| skew100 | 100 | Parabolic multiplied by $1+0.35(2y/H-1)$ |
| pulse100 | 100 | Parabolic multiplied by $1+0.10\sin(2\pi\cdot0.15t^*)$ |

The unperturbed profile is $6U(y/H)(1-y/H)$. The pulse phase continues across the restart. Spin up for 100 diameter transit times. Collect 16 more units of coarse history per condition. Evaluate 20 units from that common restart. Exclude the first eight units from scores, retaining them in all timings. Score 120 times at intervals of 0.1 with no phase alignment. This is a numerical resolution study. Re = 100 with a parabolic inlet was seen in development of 0.3.

## Joint accuracy gate

Record all four errors against the common finer solution. Require every limit simultaneously. These are project acceptance tolerances chosen for this sweep.

| Diagnostic | Limit |
|---|---:|
| Space-time relative L2 error of both velocity components on the v0.3 wake crop | 0.010 |
| Relative error of the mean drag coefficient over the scoring window | 0.010 |
| Absolute RMSE of lift coefficient averaged into common 0.1 time bins | 0.050 |
| RMSE of transverse velocity divided by U at (5D, 2D) | 0.020 |

A lift error in coefficient units avoids division by near-zero lift in a steady flow. Require finite fields and forces. Label the **strict** comparison separately when every adaptive error is also no greater than the corresponding error of the fastest qualifying uniform run. A common tolerance does not imply identical errors.

## Timing

Use the same machine for each comparison. Warm up the numerical kernel, shuffle method order within timing rounds and retain every timing. Report median wall time and paired ratios across at least three rounds for the primary comparison. Use the fastest passing uniform median per condition. Include restart, integration, controller, transfers and equivalent numerical output. Report compilation, common history generation and policy training separately. Report the ratio with model fitting added as well. Exclude reference generation, scoring and file writes. If either side misses a limit, publish the errors and withhold the matched speedup. Report slowdowns and failed conditions.

## Additional evaluation after development

The seven primary cases were visible while developing the controller. A separate Colab CPU run uses Re = 120 with skew −0.25, amplitude 0.06, forcing frequency 0.10 and a 130-unit spin-up. It uses the same limits and no changes to the controller. The phase model still fits that case's preceding 16 units of coarse history. This is a check on the algorithm at an additional condition, with a fresh fit.
