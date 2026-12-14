"""Native, single-threaded D2Q9 channel flow. All coordinates below use D as length."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile

import numpy as np
from scipy.ndimage import map_coordinates

SPEED = .05  # mean inflow in lattice units
FRAME = .1   # U*t/D between controller observations


@lru_cache(maxsize=1)
def library():
    compiler = shutil.which("c++") or shutil.which("clang++") or shutil.which("g++")
    if not compiler:
        raise RuntimeError("Install a C++17 compiler, e.g. Xcode Command Line Tools or g++.")
    with tempfile.TemporaryDirectory(prefix="wake-lbm-") as tmp:
        output = Path(tmp)/"channel.so"
        flag = "-dynamiclib" if platform.system() == "Darwin" else "-shared"
        subprocess.run([compiler, "-std=c++17", "-O3", "-march=native", "-ffp-contract=fast", "-fPIC", flag,
                        str(Path(__file__).with_suffix(".cpp")), "-o", str(output)], check=True)
        dll = ct.CDLL(str(output))
    ptr = ct.c_void_p
    for name, restype, args in (
        ("create_grid", ptr, [ct.c_int, ct.c_float]),
        ("destroy_grid", None, [ptr]),
        ("advance_grid", None, [ptr,ct.c_int,ptr]),
        ("local_grid", ct.c_int, [ptr,ptr]),
        ("export_grid", None, [ptr,ptr]),
        ("init_grid", None, [ptr,ptr]),
        ("init_child", None, [ptr,ptr]),
    ):
        fn = getattr(dll, name)
        fn.argtypes, fn.restype = args, restype
    return dll


def shape(d):
    if not isinstance(d, int) or d < 10 or d > 100 or d % 10:
        raise ValueError("Cells per diameter must be a multiple of 10 in [10,100].")
    return 41*d//10, 22*d


def resample(state, d):
    """Interpolate a common physical initial condition to cell centres."""
    target = shape(d)
    if (state.ndim != 3 or state.shape[2] != 3 or not np.isfinite(state).all()
            or state.shape[:2] != shape(state.shape[1]//22)):
        raise ValueError("Initial state must contain finite [rho-1,u,v].")
    if state.shape[:2] == target:
        return np.ascontiguousarray(state, dtype=np.float32)
    coords = (np.indices(target)+.5)*state.shape[1]/target[1]-.5
    return np.stack([map_coordinates(x, coords, order=1, mode="nearest")
                     for x in state.transpose(2,0,1)], axis=-1).astype(np.float32)


class Channel:
    """Use as a context manager. One call of advance advances 0.1 D/U."""
    def __init__(self, diameter, state=None):
        self.d = diameter
        self.size = shape(diameter)
        self.steps = 2*diameter
        self.dll = library()
        self.ptr = self.dll.create_grid(diameter, SPEED)
        self.refined = False
        if not self.ptr:
            raise MemoryError("LBM allocation failed")
        if state is not None:
            z = resample(state, self.d)
            self.dll.init_grid(self.ptr, z.ctypes.data)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        if getattr(self, "ptr", None):
            self.dll.destroy_grid(self.ptr)
            self.ptr = None

    def __del__(self):
        self.close()

    def refine(self, mask, initial=None):
        if not self.ptr or self.d > 50 or (initial is not None and self.refined):
            raise ValueError("Invalid refinement or repeated initialization")
        mask = np.asarray(mask)
        if mask.shape != self.size or not ((mask == 0) | (mask == 1)).all():
            raise ValueError("One binary flag per coarse cell is required")
        mask = np.ascontiguousarray(mask, dtype=np.uint8)
        n = self.dll.local_grid(self.ptr, mask.ctypes.data)
        if n < 0:
            self.close()
            raise ValueError("Keep a two-cell margin to the channel boundary and cover the cylinder.")
        if initial is not None:
            z = resample(initial, 2*self.d)
            self.dll.init_child(self.ptr, z.ctypes.data)
        self.refined = True
        return n

    def advance(self, frames=1):
        if not self.ptr or not isinstance(frames, int) or not 1 <= frames <= 100000:
            raise ValueError("Bad channel handle or duration")
        forces = np.empty((frames*self.steps, 2), dtype=np.float64)
        self.dll.advance_grid(self.ptr, len(forces), forces.ctypes.data)
        if not np.isfinite(forces).all():
            raise FloatingPointError("Nonfinite force")
        return forces

    def field(self):
        if not self.ptr:
            raise RuntimeError("Channel is closed")
        a = np.empty((*self.size,3), np.float32)
        self.dll.export_grid(self.ptr, a.ctypes.data)
        return a
