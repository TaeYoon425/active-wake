# Sparse sensing protocol · v0.1

## Inputs and prediction

The [PINNs example](https://maziarraissi.github.io/PINNs/) provides a numerical cylinder wake at Reynolds number 100. The [MAT file](https://github.com/maziarraissi/PINNs/blob/932f50a2d8ef4e80d1456bbae6887a73ff5166ef/main/Data/cylinder_nektar_wake.mat) and [loading code](https://github.com/maziarraissi/PINNs/blob/master/main/continuous_time_identification%20%28Navier-Stokes%29/NavierStokes.py) describe 5,000 spatial points and 200 frames spaced by 0.1 in source units.

At frame $t$, read six past transverse velocities at $(1.354,-0.041)$ from $t-6$ through $t-1$. Each additional action reads one component at one of [12 upstream sites](benchmarks/colab-cpu/sensors.csv). Reading both components costs two actions. The target averages 220 separate downstream sites.

$$
Y_{t+L}=\frac{1}{|D|}\sum_{i\in D}v_i(t+L),\qquad
D=\{i: x_i\ge 6.5,\ |y_i|\le0.4\},\qquad L=5.
$$

The input cost per window is $6+K_t$ even if history is reused. All current requests are sequential and assume zero travel and sampling latency.

## Time split and noise

| Split | Raw frames inclusive | Decision frames | Targets | Windows |
|---|---|---|---|---:|
| Train | 0–119 | 6–114 | 11–119 | 109 |
| Validate | 120–159 | 126–154 | 131–159 | 29 |
| Test | 160–199 | 166–194 | 171–199 | 29 |

Normalize each signal with frames 0–119. Add independent Gaussian noise $\mathcal N(0,0.1^2)$ in standardized input units. The noise level is an experimental assumption. Training draws new noise each batch. During evaluation each seed produces a single noise table shared across policies. Targets remain clean. Use `--noise 0` for a noiseless run.

## Model

A 32-unit GRU encodes the six historical readings. For each observed sensor, combine its embedding with its value and apply a nonlinear map. Sum tokens, divide by $\sqrt{\max(1,K)}$ and append $\log(1+K)$. A GRU cell updates the same history state from the whole observed set at each step.

Each model outputs a future scalar and 24 current sensor estimates. Training minimizes target MSE plus 0.3 times masked sensor MSE. Hidden sensor labels are available only in the auxiliary training loss. Sample a budget uniformly from 0 to 8 and choose random subsets. Each of five ensemble members has 13,817 parameters. Use batch size 64, AdamW at 0.004, 400 updates, gradient norm cap 1 and seeds 17, 37, 73, 101 and 137.

The baselines use a history GRU and a ridge regression with fixed probes. Greedily order probes by the reduction of penalized training loss, with penalty $1+n_{\rm train}\sigma_n^2$ and an unpenalized intercept. The model assumes fixed sensor IDs and one lead time. A new layout requires retraining.

## Goal-directed selection and stopping

`fixed` uses the training order. `random` samples without replacement. `uncertainty` selects the sensor with maximum ensemble variance. For `goal`, rank unobserved components by

$$
S_j=\frac{\widehat{\operatorname{Cov}}_e(\hat Y,\hat X_j)^2}
{\widehat{\operatorname{Var}}_e(\hat X_j)+\sigma_n^2+10^{-6}}.
$$

Here $e$ indexes the ensemble, $\hat X_j$ is the standardized current sensor prediction and $\hat Y$ is the standardized target prediction. Minimizing $V_Y-2aC+a^2(V_j+\sigma_n^2)$ gives the variance reduction for a linear update. Plugging in ensemble covariances approximates this reduction. A nonlinear model can still increase its error after a reading.

`Reader` returns a value only after an action. `adaptive` stops when the ensemble target standard deviation falls below a threshold, with a maximum of eight reads. Consider 21 validation quantiles plus the policy that uses all eight.

$$
\operatorname{NRMSE}=\frac{\sqrt{\frac{1}{N}\sum_i(\hat y_i-y_i)^2}}{s_{Y,\mathrm{train}}},\qquad
\tau^*=\arg\min_{\tau}\bar K_{\mathrm{val}}(\tau)
\quad\text{subject to}\quad\operatorname{NRMSE}_{\mathrm{val}}(\tau)\le0.10 .
$$

Normalize by the target standard deviation over all 120 training frames. For an infeasible threshold search, record `feasible=false` and take the lowest validation error. For a fixed budget, record the first feasible budget, or `null`. Test labels are reserved for scoring. The minimum is empirical within the candidate set.

Future tests should hold out whole trajectories at other Reynolds numbers, vary sensor failure independently from noise and calibrate uncertainty on a separate interval. The [coupled solver](METHOD_V3.md) measures computation on a different geometry. The `wall_s` field in v0.1 measures data replay and learning.
