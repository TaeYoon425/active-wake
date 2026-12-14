# Local refinement in a cylinder wake

[Run the notebook](notebooks/ActiveWake_Cylinder.ipynb) · [Results](README.md) · [Simulation](wake/channel.cpp) · [Controller](wake/local_focus.py)

## Physical setup

The [DFG 2D-2 problem](https://wwwold.mathematik.tu-dortmund.de/~featflow/en/benchmarks/cfdbenchmarking/flow/dfg_benchmark2_re100.html) specifies a 2.2 × 0.41 channel with a cylinder of diameter 0.1 centered at (0.2, 0.2), mean inlet speed 1 and kinematic viscosity 0.001. In diameter units the channel is $22D\times4.1D$ with center $(2D,2D)$. A parabolic profile peaks at 1.5 times the mean speed $U$. The Reynolds number $UD/\nu$ is 100. We report $t^*=Ut/D$.

This implementation uses a prescribed inlet flux, half-link reflection at both walls, interpolated no-slip reflection at the circle and a zero-gauge pressure outlet. The outlet approximates the benchmark's natural outflow condition. A small initial transverse perturbation excites vortex shedding. These are direct numerical calculations of a two-dimensional flow. Laboratory measurements and three-dimensional turbulence are outside this validation.

## A forecast that changes the next integration step

1. Run a coarse simulation through $t^*=100$. Collect 160 states at intervals of 0.1 up to 115.9. Fit all normalizations, phase profiles and tile templates on those states. The shared initial condition is at 116. Reset the reporting clock there.
2. At a decision, read the last six samples of $v/U$ at $(3D,2D)$. Use the [phase posterior and Hellinger score](METHOD_V2.md) to choose two distinct scalar readings sequentially. Each candidate is $u$ or $v$ at one of twelve locations, the Cartesian product of $x/D\in\{2.8,3.6,4.4,5.2\}$ and $y/D\in\{1.4,2,2.6\}$. Score disagreement on $v/U$ at $(5D,2D)$ two frames ahead. A 0.05 standard-deviation discrepancy term in normalized units regularizes inference. No artificial sensor noise is added in this experiment.
3. Use six harmonics and 384 phase bins. The templates are least-squares fits of each tile's short-wave activity **two frames ahead**. Clip negative fitted activity to zero. Average over the inferred posterior to get $F_i$. The experiment refits on the confined wake. The model never receives the fine reference or FEATFLOW data.
4. Compute coarse vorticity by central differences. Split $3.5\le x/D<9.5$, $0.5\le y/D<3.5$ into 6 × 12 tiles. Remove each tile mean and apply the interior samples of a separable Hann window. Define $A_i$ as the L2 norm of its normalized Fourier coefficients with $\max(|k_x|,|k_y|)\ge2$ cycles per tile. The localized form of the v0.2 spectral rule is $L_i=A_i+\max(A_i-A_{i,\mathrm{prev}},0)$. Use $L_i=A_i$ for the first decision.
5. Set $P_i=0.75F_i+0.25L_i$. A fixed collar from $x/D=1$ to 3.5 and $y/D=1$ to 3 covers the cylinder. Each decision selects 24 more tiles, giving $(20+24)\times0.5^2/(22\times4.1)=12.195\%$ of the rectangular area including the solid. The fine-cell count is fixed. Its location changes every 0.2 time units as needed.
6. Regrid before advancing. Feed the resulting flow back to the next decision. A change in the selected mask changes the populations, subsequent forces and velocity. The phase model needs two current probe readings. The controller also uses the full coarse simulation, and the fitting stage uses many past fields.

### Equal-area policies

| Name in output | Rule |
|---|---|
| `raw` · predictive growth | Give existing fine tiles an 8% score bonus. Starting next to the collar, repeatedly add the highest-scoring face-adjacent tile using $P$. Gaps between fine branches are possible. |
| `world` · predictive front | Blend 40% training mean and 60% $P$. Give existing fine tiles a 15% bonus. Optimize a contiguous front. |
| `reactive` · reactive front | Same front rule with $L$ replacing $P$. |
| `fixed` · fixed front | Choose the front once using average training activity. |

The front search enumerates six row widths in [0,12] with sum 24. Interior rows have at least two tiles. Adjacent widths differ by at most three, and outer rows cannot extend farther than their interior neighbors. Subtract 0.15 times the mean tile score times the sum of adjacent width differences in absolute value.

The separate [ablation driver](scripts/ablate.py) holds the growth rule constant, replays `raw` and checks its complete masks, scoring fields and probes against the saved trajectory. It then replaces $P$ by $L$ alone (`live`) or by the time mean (`mean`). This isolates forecasting within the growth policy. This extra driver reports accuracy only.

## Two-way numerical coupling

The [v0.2 Fourier solver](wake/solver.py) assumes two periodic directions. A cylinder and an open channel need different boundary handling. We retain its spectral decision rule locally and use a cell-centered D2Q9 lattice Boltzmann kernel for every cylinder calculation. [Bouzidi, Firdaouss and Lallemand](https://doi.org/10.1063/1.1399290) describe interpolated wall reflection. [Lagrava and colleagues](https://www.sciencedirect.com/science/article/pii/S002199911200157X) discuss two-way lattice refinement. The implementation below is experimental.

- Use shifted single-precision post-collision populations and a two-relaxation-time collision. For $d$ cells per diameter, $U_\mathrm{lat}=0.05$, $\tau_+=0.5+3U_\mathrm{lat}d/100$ and $\tau_-=1$. One coarse step lasts $0.05/d$ in $t^*$ units. Momentum exchange gives drag and lift, averaged over the two fine steps for each coarse step.
- Advance the complete base grid once and each **active** fine span twice. Fine spacing and time step are halved. Full rectangular storage simplifies addressing. Inactive fine cells incur allocation and mask bookkeeping but skip collision and streaming. This version makes no memory-saving claim.
- Interpolate coarse populations onto fine ghost sites with tensor-product quadratic weights $(-3,30,5)/32$, oriented toward the child. Use linear time interpolation for the middle substep. Preserve equilibrium moments during relaxation scaling. Multiply the remaining post-collision part by $(\tau_f-1)/(2(\tau_c-1))$ when transferring to the fine grid. Use the reciprocal on restriction.
- Restrict by averaging fluid children. Synchronize a two-cell overlap at every coarse step and all covered cells before regridding and export. Retained tiles keep their state. Newly activated cells start from interpolated parent populations. On the first frame all methods start from the same interpolated macroscopic state with equilibrium populations.
- The transfer lacks a strict conservative flux correction. `flux_gap` measures the absolute difference in time-mean mass flow near the inlet and outlet divided by the absolute inlet mean. The two planes are centered at $x/D=0.15$ and 21.85 after averaging to ten cells per diameter. This diagnostic can hide local or oscillating imbalances.

## Scoring

Run all methods for 200 frames from the shared initial state. Discard 80 frames from accuracy scoring to attenuate restart transients. Keep the full 200 frames for timing. The main reference has 60 cells per diameter. A separate sensitivity check uses 80. Both have discretization and outlet error.

Average each velocity field to a shared diagnostic grid of ten cells per diameter. Use both velocity components in $3<x/D<10$, $0.6<y/D<3.5$, at 120 matching times from 8.1 to 20. No phase shift or alignment is applied to this field error.

$$
E=\left(\frac{\sum_{t,x,y}\|\mathbf u-\mathbf u_\mathrm{ref}\|^2}
{\sum_{t,x,y}\|\mathbf u_\mathrm{ref}\|^2}\right)^{1/2}.
$$

This statistic describes the resolved wake on a common grid. It cannot measure lost subcell structure or accuracy at the wall. `probe_rmse` compares unshifted transverse velocities at $(5D,2D)$. Interpolate positive-going zero crossings of lift. Strouhal is the reciprocal of the mean complete period in $t^*$. Force statistics use the same complete cycles.

For an independent check, [dfg_check.py](scripts/dfg_check.py) verifies the [official archive](https://wwwold.mathematik.tu-dortmund.de/~featflow/media/dfg_bench2new_2d/20141124_dfg_bench2_official.zip). It reads `bdforces_q2_lv6_dt4` and `pointvalues_q2_lv6_dt4`, converts time by $U/D=10$, and compares frequency and force statistics. The optional phase-registered probe RMSE averages 128 phase samples per complete cycle, anchored by rising lift crossings. A small phase-registered error can coexist with accumulated timing drift. FEATFLOW is an external numerical check only. All reported speed ratios compare runs of this project's solver on one machine.

## Timing and provenance

Compile the C++17 kernel locally, fit the model and compute the reference before timing. Warm each candidate for four frames. Shuffle the order with seed 142 per experiment and use three timed rounds for the primary comparison. Each timer covers initialization from the developed state, all steps, sensor selection, changes of mesh, transfers, force evaluation and in-memory field diagnostics. Final stacking, scoring, plots, compression and I/O are outside the timer.

The manifest separates compilation, spin-up, trajectory collection and fitting. A fresh run pays these costs. A uniform solver can skip model fitting and needs no training history once an initial condition is supplied. The setup is amortized only when it can be reused. Time ratios alone do not establish equal-accuracy speedups. The archived CPU runs repeat one trajectory. The three timings measure runtime variation for that flow.

The development run used an earlier time interval and bilinear transfer. That trial motivated smoothing the front and replacing bilinear interpolation with a quadratic stencil. Both front and growth policies remain in the final comparison. Their ranking can reverse on a coarser grid. Treat this study as exploratory, including the post hoc choice to highlight predictive growth.
