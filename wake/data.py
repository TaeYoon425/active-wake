"""Replay data, spatial design and train-only normalization."""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import numpy as np
from scipy.io import loadmat

REV = "932f50a2d8ef4e80d1456bbae6887a73ff5166ef"
URL = f"https://raw.githubusercontent.com/maziarraissi/PINNs/{REV}/main/Data/cylinder_nektar_wake.mat"
SHA256 = "99d9e1f9da7d2dff113ff2723373237b455e2de6c6747ac681846fe86fbba3d0"


def fetch(cache):
    """Pin both revision and bytes. Never replace a corrupt existing file silently."""
    path = Path(cache) / "cylinder_nektar_wake.mat"
    if path.exists():
        if sha256(path.read_bytes()).hexdigest() != SHA256:
            raise ValueError(f"Checksum mismatch at {path}. Move this file aside and retry.")
        return path
    path.parent.mkdir(exist_ok=True, parents=True)
    with urlopen(URL, timeout=60) as response:
        raw = response.read(24_081_985)
    if sha256(raw).hexdigest() != SHA256:
        raise ValueError("Unexpected response for cylinder_nektar_wake.mat")
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(raw)
    Path(tmp.name).replace(path)
    return path


@dataclass
class Series:
    time: np.ndarray            # [T]
    history: np.ndarray         # [T] fixed reference, v
    probes: np.ndarray          # [T,M] scalar actions, one u or v reading each
    target: np.ndarray          # [T] downstream spatial mean of v
    layout: np.ndarray          # [M,3] x,y,component (0=u, 1=v)
    reference: np.ndarray       # [2]
    target_n: int


def extract(xy, velocity, time):
    t = np.asarray(time).reshape(-1)
    if xy.ndim != 2 or xy.shape[1] != 2 or velocity.shape != (len(xy), 2, len(t)):
        raise ValueError("Expected X_star[N,2], U_star[N,2,T] and t[T,1].")
    if not all(np.isfinite(a).all() for a in (xy, velocity, t)):
        raise ValueError("Non-finite data")
    if len(t) < 2 or t[1] <= t[0] or not np.allclose(np.diff(t), t[1] - t[0]):
        raise ValueError("Expected strictly increasing, evenly spaced times")

    def nearest(x, y):
        return int(np.square(xy - [x, y]).sum(axis=1).argmin())

    ref = nearest(1.35, 0.0)
    sites = [nearest(x, y) for x in (2., 3.2, 4.4, 5.6) for y in (-0.8, 0., 0.8)]
    downstream = (xy[:, 0] >= 6.5) & (abs(xy[:, 1]) <= 0.4)
    if (len(set([ref] + sites)) != 13 or not downstream.any()
            or downstream[[ref] + sites].any()):
        raise ValueError("Sites coincide or overlap the target, or target is empty")
    layout = np.array([[*xy[i], c] for i in sites for c in (0, 1)])
    return Series(t, velocity[ref, 1], velocity[sites].reshape(len(layout), -1).T,
                  velocity[downstream, 1].mean(0), layout, xy[ref], int(downstream.sum()))


def load(source, cache):
    if source == "synthetic":
        # Kinematic test fixture only. This is not a numerical fluid solver.
        x, y = np.meshgrid(np.linspace(1., 8., 32), np.linspace(-2., 2., 15))
        xy = np.c_[x.ravel(), y.ravel()]
        t = np.arange(200) / 10
        x, y = xy.T[:, :, None]
        phase = 1.15 * t - 1.23 * x + 0.15 * np.sin(t * 0.85)
        u = 1 + np.exp(-y*y) * (0.1 * np.sin(2*phase) + y * np.cos(phase))
        v = 0.5 * np.exp(-y*y) * np.sin(phase + 0.3*y)
        return extract(xy, np.stack((u, v), axis=1), t)
    if source != "cylinder":
        raise ValueError(source)
    d = loadmat(fetch(cache), variable_names=["X_star", "U_star", "t"])
    return extract(d["X_star"], d["U_star"], d["t"])


@dataclass
class Split:
    anchor: np.ndarray          # [B] decision frame indices
    history: np.ndarray         # [B,H], measured t-H ... t-1
    probes: np.ndarray          # [B,M], replay table at t, accessed via reader at test
    target: np.ndarray          # [B], clean QoI at t+L


def prepare(series, history, horizon, noise, seed):
    """Split frames before slicing. Reuse one noise draw per held-out sample. Train noise is drawn online."""
    n = len(series.time)
    bounds = [0, 3*n//5, 4*n//5, n]
    if history < 1 or horizon < 1 or history + horizon >= min(np.diff(bounds)):
        raise ValueError("Need H,L >= 1 and H+L smaller than each temporal block.")
    if not np.isfinite(noise) or noise < 0:
        raise ValueError("Noise must be finite and non-negative")
    raw = np.column_stack([series.history, series.probes, series.target])
    fit = raw[:bounds[1]]
    mean, std = fit.mean(0), fit.std(0)
    if np.any(std < 1e-9):
        raise ValueError("Constant training signal")
    z = (raw - mean) / std
    rng = np.random.default_rng(seed)
    held = z[bounds[1]:, :-1]
    held += noise * rng.standard_normal(held.shape)
    z = z.astype(np.float32)
    parts = {}
    for name, lo, hi in zip(("train", "val", "test"), bounds, bounds[1:]):
        a = np.arange(lo + history, hi - horizon)
        parts[name] = Split(a, z[a[:, None] - np.arange(history, 0, -1), 0],
                            z[a, 1:-1], z[a + horizon, -1])
    return parts, {"bounds": bounds, "mean": mean.tolist(), "std": std.tolist()}
