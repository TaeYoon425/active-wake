# Phase-based sensing and global grid control · v0.2

## Phase model

Use the [v0.1 splits, noise and sensor geometry](METHOD.md). Each training row contains six delayed readings, 24 current candidate components and the downstream target five frames ahead. Three singular components account for about 97% of the centered, standardized training matrix's squared norm. This motivates testing a low-dimensional phase model.

$$
f_j(\theta)=c_{j0}+\sum_{r=1}^{8}[a_{jr}\cos(r\theta)+b_{jr}\sin(r\theta)].
$$

Search for a fundamental frequency and refine it with eight harmonics, solving for the coefficients by least squares at each frequency. The fitted period is about 59.02 frames. The target profile $g$ already includes the five-frame delay. At inference, start with uniform probabilities on 768 phases. The decision receives the readings in $B$ and has no access to the test frame index.

$$
p(\theta\mid B)\ \propto\ \exp\left[-\frac12\sum_{i\in B}\frac{(z_i-f_i(\theta))^2}{s_i^2}\right].
$$

Add the assumed sensor variance to the training residual MSE floored at $10^{-6}$. Errors are conditionally independent in this approximation. Predict the posterior mean of $g$.

## Choosing a sensor

Take the central quantile of each of 16 equal-probability bins. Evaluate each unobserved component by the squared Hellinger distance between equal-variance Gaussian readings, weighted by disagreement on the future target.

$$
S_j=\sum_{a<b}
[g(\theta_a)-g(\theta_b)]^2
\left[1-\exp\left(-\frac{[f_j(\theta_a)-f_j(\theta_b)]^2}{8s_j^2}\right)\right].
$$

Read the winner, update the weights and repeat. A sensor giving the same value at two phases contributes zero for that pair. This heuristic has no global optimality guarantee. The fixed-budget experiment reads two current scalars.

`phase_stop` uses posterior target SD including residual variance. Choose the lowest mean reading count under validation NRMSE 0.04 from 21 uncertainty quantiles plus the full-budget rule. If infeasible, minimize validation error and flag the run.

## Comparators

- `legacy_goal` and `legacy_fixed` retrain the v0.1 ensemble and history GRU with 400 updates per model. `ridge` uses the fixed sensors.
- `phase_original` uses the legacy fixed layout with the phase predictor.
- `phase_static` evaluates all 276 pairs. Minimize phase-averaged squared target derivative divided by the combined Fisher information from history and selected probes. Extend larger sets greedily.
- `phase_active` uses the score above. For each method and seed, time a batch of 29 forecasts seven times. Report the median of per-seed medians. Exclude fitting, loading and communication latency.

Additional noise seeds 2001–2030 vary measurement noise on the same previously examined test interval. They give a sensitivity study within one trajectory.

## Spectral solver

On $[0,2\pi)^2$ with periodic boundaries, zero mean velocity and no forcing, solve

$$
\partial_t\omega=-\nabla\cdot(\mathbf u\omega)+\nu\Delta\omega,\quad
-\Delta\psi=\omega,\quad \mathbf u=(\partial_y\psi,-\partial_x\psi).
$$

Evaluate the flux in real space and keep $\max(|k_x|,|k_y|)<N/3$. Integrate diffusion with an integrating factor and the nonlinear term with third-order Runge–Kutta. A CFL violation aborts the run.

Every four steps estimate future spectral magnitude by $a_k+\max(a_k-b_k,0)$, where $b_k$ is the previous magnitude. After a resize, use $a_k$ alone. Expand one level if the predicted fraction of the vorticity L2 norm beyond about 87% of the retained band exceeds 0.004. Shrink with available history only if the corresponding test on the next smaller grid is below 0.002. Available sizes are 48, 64, 96, 128, 160 and 192. Growing the grid cannot recover discarded modes.

## Timing and error

Vortex merger and decay use viscosity 0.016. Shear uses 0.001. Project the same initial spectrum onto each grid and integrate from 0 to 4 with $\Delta t=0.0125$. Compare to 256² at 0.00625 at 41 times including the initial state. Zero-pad smaller spectra and compute relative L2 errors. Require peak errors at most 0.001 in velocity and 0.005 in vorticity. The convergence check uses 320² and 0.003125.

Warm up each method and shuffle twelve fixed grids plus the adaptive grid for three rounds. Time projection, stepping, control, resizing and in-memory snapshots. Exclude initial data generation, reference integration, scoring, plots and disk writes. Divide the fastest passing fixed median by the adaptive median if both pass. Count $3\sum_t N_t^2$ stage points separately.

## Background

[Phase synchronization in cylinder wakes](https://doi.org/10.1017/jfm.2020.772), [goal-oriented Bayesian design](https://arxiv.org/abs/2403.18072), [decaying 2D vorticity](https://arxiv.org/abs/chao-dyn/9709020) and [error-driven refinement](https://www.sciencedirect.com/science/article/pii/S0045793022003280) inform these experiments. The specific scores and control rules are experimental designs. We make no claim of priority.
