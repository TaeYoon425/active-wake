# Online prediction and two-level integration

[Results](README.md) · [Evaluation protocol](PROTOCOL_V5.md) · [Prediction code](wake/online.py) · [Simulator](wake/live.py) · [Test suite](tests/test_online.py)

## Physical problem

The [channel geometry and force calculation](METHOD_V3.md) follow the earlier cylinder studies. Length is in cylinder diameters $D$, velocity in nominal bulk inlet speed $U$ and time in $D/U$. The inlet is parabolic with variable magnitude $b$ and skew $s$. For channel height $H=4.1D$ and $\eta=y/H$,

$$
u_{\rm in}/U = 6 b(t^*)\,\eta(1-\eta)[1+s(t^*)(2\eta-1)].
$$

Nominal $\mathrm{Re}=UD/\nu$ stays fixed. The instantaneous bulk Reynolds number varies with $b$. The incoming velocity is prescribed at each lattice step midpoint. The viscosity and force normalization continue to use nominal $U$. The [inlet generator](wake/driven.py) supplies identical continuous profiles to all grids. The solver holds the schedule separately from the model.

- **Ramp** uses a difference of two smooth hyperbolic tangents with unequal rise and fall times.
- **Chirp** varies speed by ±7%. The dimensionless frequency increases from 0.08 to 0.24 during evaluation, with skew 0.18.
- **Gusts** use four Gaussian pulses of different signs, widths and onset times. Skew varies with speed.
- **Random** uses two independent sequences of seeded uniform samples spaced 1.6 time units apart. Cubic smoothstep interpolation limits the magnitude variation to ±8.5% and the skew to ±0.26. The [follow-up](scripts/confirm_online.py) uses the same generator with two new seeds.

The common spin-up runs at 20 cells per diameter to $t^*=116$. The last 160 fields are retained for the legacy phase policy. Every method restarts from the same final macroscopic field, interpolated onto its grid with equilibrium populations. Each run integrates 200 frames through $t^*=136$. The velocity output covers $3<x/D<10$ and $0.6<y/D<3.5$ at 10 cells per diameter. Both components occupy a 29 × 70 grid. One output frame spans 0.1 time units. The numerical reference is a separate uniform solution at 60 cells per diameter.

## How the model learns

Let $x_t$ be the 4,060 velocity components observed after spatial averaging. A single vector of six weights is shared across components and locations. The model estimates the correction to linear extrapolation from recent increments $d_t=x_t-x_{t-1}$. Stack six increments as rows of $H_t$, newest first. At time $t$ the newly available label for the preceding feature matrix is $d_t-d_{t-1}$.

$$
G_t=0.96G_{t-1}+H_{t-1}H_{t-1}^{T},\qquad
b_t=0.96b_{t-1}+H_{t-1}(d_t-d_{t-1}).
$$

$$
w_t=(G_t+0.002 I)^{-1} b_t,\qquad
\hat x_{t+1}=x_t+d_t+H_t^{T}w_t .
$$

The code solves the six-dimensional linear system directly. The first forecast holds the initial observation. Linear extrapolation is used while the history fills. From the seventh observed increment onward, fitting precedes the new prediction. We accumulate 199 observed increments and perform 193 fits in a 200-frame run. The first frame of every run starts with zero coefficients, no fitted checkpoint and no recorded past. The model reads no future inlet values, reference solution, phase, clock or future observations. A test changes future forcing and verifies identical forecasts and masks up to the first affected transition.

The model predicts the next observed velocity field. Pressure, lattice populations and forces still come from the physical solver. The controller receives the whole diagnostic crop. A sparse physical sensor implementation would require a different observation model.

## How the prediction changes the computation

1. Use the forecasted velocity field to compute centered second differences and a tile-wise L2 norm of the discrete velocity Laplacian. Duplicate the first available row to cover the 0.5–0.6D strip absent from diagnostics. At the first and last measured rows use the streamwise second difference only.
2. Check placement every three frames. If the previous forecast's velocity RMSE is at least 0.013 in units of $U$, allow a check after two frames. Start with a check at frame zero. Keep unchanged masks in place.
3. Grow a connected set from the cylinder patch. Retain the [earlier 8% priority bonus](METHOD_V4.md#spatial-refinement) on existing tiles. Target 60% of predicted curvature activity with 16 to 36 half-diameter tiles. The cap can bind. The permanent patch covers $1.35\le x/D<3.5$ and $1\le y/D<3$. The upstream edge was moved downstream from $1D$ during development.
4. Regrid before advancing the next frame. Use 40 cells per diameter within the selected region and 20 elsewhere. Fine cells take two substeps per coarse step. Feed the computed field into the next update.

The `live` ablation applies the same interface and growth rule to the current field. It uses the three-frame schedule without prediction-error triggers. This comparison measures the combined impact of forecasting and early checks. The `phase` baseline retains the 0.4 phase prior, 70% spectral target, original collar, two-frame check and interpolated midpoint under the same time-varying inlet. Several changes contribute to the overall speed difference.

## Coarse and fine boundary transfer

The [new driver](wake/unsteady.cpp) reuses the same [D2Q9 collision and wall kernel](wake/channel.cpp) as the uniform solver. At the beginning of each coarse step it interpolates each required ghost population $g_n$ from the parent. Fill the first substep with $g_n$ and predict the midpoint using $g_n+(g_n-g_{n-1})/2$. At frame boundaries hold $g_n$ for both substeps so new masks never inherit invalid history. This removes one spatial interpolation per ghost per coarse step. Only one covered parent layer is synchronized during subcycling. The coarse streaming stencil and ghost interpolation read no deeper than that layer. All covered cells still synchronize at export and on regridding.

On the restricted layer start with the mean of four child populations. Compute the sum of two second differences of paired child values, using an inward stencil at a patch boundary. Subtract this sum times $-3/64$ upstream of the cylinder center or $1/64$ downstream, then scale nonequilibrium populations with the existing relaxation rule. This empirical correction smooths the upstream transfer and partially compensates for downstream averaging. The coefficients and timing rule were explored on development cases. Stronger smoothing caused unstable pilot trajectories and was rejected. Neither exact flux conservation nor stability at higher Reynolds numbers is established.

## Measurement and interpretation

The [benchmark driver](wake/study.py) times each complete run from construction of a fresh policy through cleanup. For `world` the timer includes observation, online fitting, forecasting, decisions, remapping, boundary operations, integration, force evaluation and diagnostic arrays. There is no additional data collection or fitting pass. The legacy policy also receives a separate charge for collecting its 160 training fields. For controller-only comparisons, `control_s` includes fitting for the online method and excludes the older policy's one-time training. Its breakdown is in [times.csv](benchmarks/v5/mac/times.csv). Independent medians of timing components need not add to the median total.

The ratio labeled **with spin-up** adds the same measured physical development cost through time 116 to both uniform and online times. This includes the final 160 frames once. Compilation, reference generation, accuracy evaluation, file writes and plotting are reported separately where timed or excluded. A fresh process may also pay for compilation. The Mac study reused reference arrays bound to the initial field and source hashes. The Colab and additional random studies generated their own references. Each timed repetition refits online and its output must match hashes from the first repetition.

Three shuffled rounds give timing variation for one trajectory per inlet. The reported ratio divides median uniform time by median online time. Paired bounds divide times within rounds. These are descriptive observations. The [protocol](PROTOCOL_V5.md) fixes the pass criteria. Results use frames 81–200 with no phase adjustment. Relative velocity error is the square root of accumulated squared differences divided by accumulated reference energy. Mean drag uses an absolute relative difference. Lift and the transverse probe at $(5D,2D)$ use absolute RMSE. The strict test requires every individual error to be at most the corresponding error of the fastest passing uniform candidate. A tie or regression in runtime is still visible as a ratio at or below one.

The forecast score compares each predicted field with the immediately following simulated field. Persistence and linear extrapolation use precisely the same measured history. Columns ending in `_fine` compare those guesses to the 60-cell solution, including both forecast and accumulated simulation error. The forecast score is distinct from the integrated wake error. The [independent audit](scripts/audit_online.py) checks hashes, masks, timing and score calculations from the archived diagnostics. With `--arrays` it also verifies the dense trajectory and prediction arrays.

## Sensitivity during installation checks

Three separate [single-round package checks](benchmarks/v5/packaging.csv) on the Mac reproduced the exact Re 80 chirp trajectories, predictions and masks. Ratios were 1.16× in a notebook run, 1.13× from the installed wheel and 0.78× in a second notebook run during release checks. The last run was slower than uniform CFD. These software checks used a cached reference, one fixed order and no isolation from other work. They are separate from the three-round studies. Modest timing differences on the Mac should be verified on the intended machine.

## Scope

This is a controlled 2D spatial-resolution comparison under prescribed nonperiodic boundary conditions. A 60-cell reference retains discretization error and shares kernels with all candidates. Spatial averaging suppresses subcell errors. These short rollouts do not establish long-term drift, laboratory agreement, performance against third-party software or validity in turbulent 3D flows. The first four profiles were visible during development. The fifth used a previously unused seed and Reynolds number combination. The two follow-ups test new signals after seeing the primary results.
