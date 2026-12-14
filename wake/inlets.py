"""Fixed development, generalization and duration suites for the channel."""
from dataclasses import dataclass

import numpy as np

from .driven import CASES, Inlet


@dataclass(frozen=True)
class Disturbance(Inlet):
    """Independent speed and asymmetry, evaluated at physical step midpoints."""

    def values(self, t):
        if self.profile == "random":
            return super().values(t)
        t = np.asarray(t, dtype=float)
        rng = np.random.default_rng(self.seed)
        if self.profile == "rapid":
            # Faster, stronger changes with independent timing in each component.
            def interpolate(period):
                knots = rng.uniform(-1., 1., 257)
                u = t / period
                k = np.floor(u).astype(int)
                if np.any(k < 0) or np.any(k >= len(knots)-1):
                    raise ValueError("Drive outside knot range")
                z = u-k
                return knots[k] + z*z*(3-2*z)*(knots[k+1]-knots[k])
            return 1. + .12*interpolate(.80), .36*interpolate(1.05)
        if self.profile == "bursts":
            # A marked train of asymmetric events on a drifting background.
            phase = rng.uniform(0, 2*np.pi, 2)
            centers = np.arange(1., 181., 3.75) + rng.uniform(-.85, .85, 48)
            width = rng.uniform(.42, 1.25, 48)
            signs = rng.choice([-1., 1.], (48, 2))
            z = .32*np.sin(t[..., None]*np.array([.27, .43]) + phase)
            for m, w, pair in zip(centers, width, signs):
                bump = np.exp(-((t-m)/w)**2)
                z += bump[..., None]*pair
            z = np.tanh(1.2*z)
            return 1. + .14*z[..., 0], .40*z[..., 1]
        raise ValueError("Unknown disturbance family")


DEVELOPMENT = {**CASES, "new60": Inlet(60, "random", 26061),
               "new80": Inlet(80, "random", 26081)}
FAMILIES = ("random", "rapid", "bursts")
LEVELS = (60, 80, 110, 140)
HELD = {f"{name}{re}{tag}": Disturbance(re, name, 600000+10000*i+10*re+j)
        for i, name in enumerate(FAMILIES) for re in LEVELS
        for j, tag in enumerate("ab")}
LONG = {"long80": Disturbance(80, "rapid", 630801),
        "long140": Disturbance(140, "bursts", 631401)}
TIMED = ("random80a", "random140a", "rapid60a", "rapid110a", "bursts80a", "bursts140a")
SUITE = {**DEVELOPMENT, **HELD, **LONG}


def length(name):
    if name not in SUITE:
        raise ValueError("Unknown inlet")
    return 400 if name in LONG else 200
