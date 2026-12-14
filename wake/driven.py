"""Continuous prescribed inlet traces for aperiodic wake experiments."""
import ctypes as ct
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile

import numpy as np

from .channel import Channel, SPEED, shape, resample


@dataclass(frozen=True)
class Inlet:
    reynolds: int
    profile: str
    seed: int = 0

    def values(self, t):
        """Return bulk speed factor and profile skew at physical time t*."""
        x = np.asarray(t, dtype=float) - 116.
        if self.profile == "ramp":
            a = np.tanh((x-4.)/1.8) - np.tanh((x-14.)/2.5)
            return 1.+.055*a, -.12+.09*a
        if self.profile == "chirp":
            phi = 2*np.pi*(.08*x+.004*np.maximum(x,0)**2)
            return 1.+.07*np.sin(phi), .18*np.ones_like(x)
        if self.profile == "gust":
            z = sum(a*np.exp(-((x-m)/w)**2) for a,m,w in
                    ((.09,1.7,1.15),(-.08,8.9,1.25),(.12,13.4,1.6),(-.05,17.2,.9)))
            return 1.+z, -.16+1.2*z
        if self.profile == "random":
            t = np.asarray(t, dtype=float)/1.6
            i = np.floor(t).astype(int)
            if np.any(i < 0) or np.any(i >= 256):
                raise ValueError("Random drive outside its time domain")
            knots = np.random.default_rng(self.seed).uniform(-1.,1.,(257,2))
            s = t-i
            z = knots[i]+(s*s*(3-2*s))[...,None]*(knots[i+1]-knots[i])
            return 1.+.085*z[...,0], .26*z[...,1]
        if self.profile == "steady":
            return 1.+0*x, x*0
        raise ValueError("Unknown inlet profile")

    def trace(self, start, d, frames):
        t = start + (np.arange(frames*2*d)+.5)*SPEED/d
        return np.column_stack(self.values(t)).astype(np.float64, copy=False)


CASES = dict(ramp60=Inlet(60,"ramp"), chirp80=Inlet(80,"chirp"),
             gust100=Inlet(100,"gust"), random120=Inlet(120,"random",721),
             random150=Inlet(150,"random",1597))


@lru_cache(maxsize=1)
def native():
    compiler = shutil.which("c++") or shutil.which("clang++") or shutil.which("g++")
    if not compiler:
        raise RuntimeError("A C++17 compiler is required")
    with tempfile.TemporaryDirectory(prefix="wake-inlet-") as tmp:
        out = Path(tmp)/"wake.so"
        flag = "-dynamiclib" if platform.system()=="Darwin" else "-shared"
        subprocess.run([compiler,"-std=c++17","-O3","-march=native","-ffp-contract=fast",
                        "-fPIC",flag,str(Path(__file__).with_name("unsteady.cpp")),"-o",str(out)],
                       check=True)
        dll = ct.CDLL(str(out))
    p, i, f = ct.c_void_p, ct.c_int, ct.c_float
    for name,ret,args in (
        ("create_flow", p, [i,f,f,f,f,f,ct.c_double,i]),
        ("destroy_grid", None, [p]), ("local_grid", i, [p,p]), ("init_grid", None, [p,p]),
        ("init_child", None, [p,p]), ("export_grid", None, [p,p]),
        ("thin_overlap", i, [p]), ("driven_steps", None, [p,i,p,p,i]),
    ):
        fn = getattr(dll,name)
        fn.argtypes, fn.restype = args,ret
    return dll


class DrivenChannel(Channel):
    """The forcing schedule stays inside the solver, separate from observations."""
    def __init__(self, d, case, initial=None, *, start=116., frames=200, mode=0):
        self.size = shape(d)
        if not (20 <= case.reynolds <= 180 and np.isfinite(start) and start >= 0
                and isinstance(frames,int) and 1 <= frames <= 10000):
            raise ValueError("Invalid Re, start or duration")
        if mode not in (0,1) or (mode and d != 20):
            raise ValueError("The accelerated interface requires a 20-cell parent")
        self.d, self.steps, self.index, self.mode = d,2*d,0,mode
        self.refined = False
        self.dll = native()
        self._inlet = np.ascontiguousarray(case.trace(start,d,frames), dtype=np.float64)
        if self._inlet.shape != (self.steps*frames,2) or not np.isfinite(self._inlet).all():
            raise ValueError("Invalid inlet trace")
        self.ptr = self.dll.create_flow(d,SPEED,case.reynolds,0.,0.,0.,start,1)
        if not self.ptr:
            raise MemoryError("Unable to create the flow domain")
        if initial is not None:
            z = resample(initial,d)
            self.dll.init_grid(self.ptr,z.ctypes.data)

    def refine(self,mask,initial=None):
        if self.mode:
            # Keep the wall off the restricted rim and use complete tile stencils.
            m = np.asarray(mask)
            if m.shape!=self.size or not m[20:60,27:70].all():
                raise ValueError("Missing cylinder patch")
            block = m[10:70,70:190].reshape(6,10,12,10)
            if (not np.all(block==block[:,:1,:,:1]) or
                    np.count_nonzero(m) != 40*43+np.count_nonzero(block)):
                raise ValueError("Expected whole half-diameter tiles")
        n=super().refine(mask,initial)
        if self.mode:
            self.dll.thin_overlap(self.ptr)
        return n

    def advance(self, frames=1):
        if not self.ptr or type(frames) is not int or frames<1:
            raise ValueError("Invalid step count or closed channel")
        end = self.index+frames*self.steps
        if end>len(self._inlet):
            raise ValueError("No inlet data beyond the configured duration")
        force = np.empty((end-self.index,2))
        self.dll.driven_steps(self.ptr,len(force),self._inlet[self.index:end].ctypes.data,
                              force.ctypes.data,self.mode)
        self.index = end
        if not np.isfinite(force).all():
            raise FloatingPointError("Nonfinite force")
        return force


def observe(field):
    """Average the wake onto the common 10 cells/D grid."""
    r = field.shape[1]//220
    a = field[6*r:35*r,30*r:100*r,1:]
    return a.reshape(29,r,70,r,2).mean((1,3))
