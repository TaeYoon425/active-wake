"""Two-dimensional incompressible Navier–Stokes on [0,2π)², both axes periodic.

State: zero-mean scalar vorticity, forward-normalised real FFT coefficients.
No mean velocity, external forcing, obstacles or solid walls. One time step is
Kutta's third-order method in an integrating factor for diffusion.
"""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.fft import irfft2, rfft2


@lru_cache(maxsize=12)
def grid(n):
    if n < 12 or n % 2:
        raise ValueError("Use an even grid of at least 12 points per side")
    kx, ky = np.meshgrid(np.arange(n//2+1), np.rint(np.fft.fftfreq(n)*n))
    radius = np.maximum(abs(ky), kx).astype(int)
    k2 = kx**2 + ky**2
    inv = 1./np.maximum(k2, 1)
    inv[0, 0] = 0
    keep = (3*radius < n) & (radius > 0)
    # ω = v_x - u_y. ψ = (-Δ)^(-1)ω, u=ψ_y, v=-ψ_x.
    velocity = np.stack([1j*ky*inv, -1j*kx*inv])
    flux = -1j*np.stack([kx, ky])*keep
    factor = np.where((kx == 0) | (kx == n//2), 1., 2.)
    for field in (radius, k2, inv, keep, velocity, flux, factor):
        field.flags.writeable = False
    return radius, k2, inv, keep, velocity, flux, factor


def project(field):
    """Project a real periodic vorticity array onto the dealiased Fourier space."""
    w = np.asarray(field, float)
    if w.ndim != 2 or w.shape[0] != w.shape[1] or not np.isfinite(w).all():
        raise ValueError("Expected a finite square vorticity array")
    if abs(w.mean()) > 1e-10*max(1., abs(w).max()):
        raise ValueError("Periodic vorticity must have zero mean")
    return rfft2(w, norm="forward")*grid(len(w))[3]


def resize(w, n):
    """Copy signed frequencies without renormalizing or folding high modes."""
    m = len(w)
    keep = grid(n)[3]
    if w.shape != (m, m//2+1):
        raise ValueError("Expected an rfft2 spectrum")
    if m == n:
        return w.copy()*keep
    limit = (min(m, n)-1)//3
    result = np.zeros(keep.shape, dtype=complex)
    result[:limit+1, :limit+1] = w[:limit+1, :limit+1]
    result[-limit:, :limit+1] = w[-limit:, :limit+1]
    return result*keep


def fields(w):
    """Return u, v and vorticity on the current grid."""
    return (*irfft2(grid(len(w))[4]*w, norm="forward"), irfft2(w, norm="forward"))


def norms(w):
    """RMS velocity and RMS vorticity, using the rFFT form of Parseval's equality."""
    g = grid(len(w))
    power = abs(w)**2*g[6]
    return np.array([np.sqrt(np.sum(power*g[2])), np.sqrt(power.sum())])


class Stepper:
    def __init__(self, n, dt, viscosity):
        if not np.isfinite([dt, viscosity]).all() or dt <= 0 or viscosity < 0:
            raise ValueError("Expected dt > 0 and viscosity >= 0")
        self.n, self.dt = n, dt
        _, k2, _, _, self.vel, self.flux, _ = grid(n)
        self.half = np.exp(-.5*dt*viscosity*k2)
        self.full = self.half**2
        self.max_cfl = 0.

    def advect(self, w):
        uv = irfft2(self.vel*w, norm="forward")
        cfl = self.dt*self.n/(2*np.pi) * np.sum(np.max(abs(uv), axis=(1, 2)))
        if not np.isfinite(cfl) or cfl > .95:
            raise FloatingPointError(f"Advective CFL {cfl:.3g} exceeds guard. Reduce dt.")
        self.max_cfl = max(self.max_cfl, float(cfl))
        uv *= irfft2(w, norm="forward")
        a, b = rfft2(uv, norm="forward")*self.flux
        return a+b

    def step(self, w):
        h, a, b = self.dt, self.half, self.full
        k1 = self.advect(w)
        k2 = self.advect(a*(w + .5*h*k1))
        k3 = self.advect(b*(w-h*k1)+2*h*a*k2)
        return b*w + (h/6)*(b*k1+4*a*k2+k3)


@dataclass(frozen=True)
class Focus:
    """A spectral attention controller. It changes the actual FFT sizes."""
    levels: tuple = (48, 64, 96, 128, 160, 192)
    every: int = 4
    tail: float = 0.002

    def __post_init__(self):
        if (not self.levels or tuple(sorted(set(self.levels))) != self.levels or
                self.every < 1 or not 0 < self.tail < 1):
            raise ValueError("Invalid controller settings")
        for n in self.levels:
            grid(n)

    def choose(self, w, previous):
        # The outer band acts as a peripheral detector. Project one interval
        # ahead only for growing amplitudes, avoiding phase-rotation artifacts.
        n = len(w)
        i = self.levels.index(n)
        radius, _, _, _, _, _, factor = grid(n)
        mag = abs(w)
        forecast = mag + np.maximum(mag - previous, 0.) if previous is not None else mag
        power = forecast**2*factor
        shells = np.bincount(radius.ravel(), weights=power.ravel())
        tails = np.sqrt(np.cumsum(shells[::-1])[::-1] / max(power.sum(), 1e-30))
        edge = tails[int(.87*((n-1)//3))]
        if i+1 < len(self.levels) and edge > 2*self.tail:
            return self.levels[i+1]
        # Reserve guard modes on a smaller grid. Require a full quiet interval
        # before shrinking again. Refinement can occur at the very next check.
        if i and previous is not None:
            smaller = self.levels[i-1]
            if tails[int(.87*((smaller-1)//3))] < self.tail:
                return smaller
        return n


@dataclass
class Solution:
    times: np.ndarray
    spectra: list
    sizes: np.ndarray
    max_cfl: float

    @property
    def work(self):
        """Number of physical collocation points visited by the three RK stages."""
        return int(3*np.sum(self.sizes.astype(np.int64)**2))

    @property
    def final(self):
        return fields(self.spectra[-1])


def integrate(initial, *, dt, steps, viscosity, n=None, focus=None, save_every=10):
    """Integrate a common resolved initial spectrum. Use either fixed n or Focus."""
    if (n is None) == (focus is None):
        raise ValueError("Supply exactly one of n or focus")
    if steps < 1 or save_every < 1:
        raise ValueError("Positive step and output intervals required")
    if not np.isfinite(initial).all():
        raise ValueError("Non-finite initial condition")
    size = n if focus is None else focus.levels[-1]
    w = resize(initial, size)
    kernels = {}
    times, snapshots = [0.], [w.copy()]
    sizes = np.empty(steps, int)
    previous = abs(w)
    for i in range(steps):
        if focus is not None and i and i % focus.every == 0:
            requested = focus.choose(w, previous)
            if requested != size:
                w = resize(w, requested)
                size = requested
                previous = None
            else:
                previous = abs(w)
        if size not in kernels:
            kernels[size] = Stepper(size, dt, viscosity)
        sizes[i] = size
        w = kernels[size].step(w)
        if (i+1) % save_every == 0 or i+1 == steps:
            snapshots.append(w.copy())
            times.append(dt*(i+1))
    return Solution(np.asarray(times), snapshots, sizes,
                    max(step.max_cfl for step in kernels.values()))


def compare(solution, reference):
    """Peak relative L2 errors over the SAME output times including initial data."""
    if (len(solution.times) != len(reference.times)
            or not np.allclose(solution.times, reference.times, atol=1e-12, rtol=0)):
        raise ValueError("Compare at identical physical times")
    rows = []
    for w, ref in zip(solution.spectra, reference.spectra):
        if len(w) > len(ref):
            raise ValueError("Reference must be at least as fine as the trial")
        rows.append(norms(resize(w, len(ref))-ref) / np.maximum(norms(ref), 1e-15))
    return np.array(rows)


def initial_condition(case, n=256, seed=2026):
    """Smooth reproducible flows on the 2π torus. No reference trajectory needed."""
    x, y = np.meshgrid(np.arange(n)*2*np.pi/n, np.arange(n)*2*np.pi/n)
    if case == "taylor":
        vorticity = 2*np.sin(x)*np.sin(y)
    elif case == "merger":
        def spot(cx, cy, width):
            return np.exp((np.cos(x-cx)+np.cos(y-cy)-2)/width**2)
        vorticity = (6*(spot(2.72, 3.3, .112) + spot(3.56, 3., .112))
                     - 1.3*spot(3.14, 3.14, .39) + .35*np.cos(y))
    elif case == "shear":
        width = .24
        vorticity = (-np.cos(y)/width/np.cosh(np.sin(y)/width)**2
                     + .5*np.cos(2*x) + .1*np.cos(3*x))
    elif case == "decay":
        rng = np.random.default_rng(seed)
        k2 = grid(n)[1]
        z = rfft2(rng.normal(size=(n, n)), norm="forward")
        z *= (k2/90)*np.exp(-k2/180)
        vorticity = irfft2(z, norm="forward")
        vorticity = 1.6*vorticity/vorticity.std()+.32*np.sin(x+y)
    else:
        raise ValueError("Unknown flow")
    return project(vorticity - vorticity.mean())
