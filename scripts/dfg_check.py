"""Independent comparison to the FEATFLOW Q2/P1disc level 6, dt4 reference."""
import argparse
import csv
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from wake.cylinder import cycles
from wake.cylinder_bench import write_rows

URL = ("https://wwwold.mathematik.tu-dortmund.de/~featflow/media/"
       "dfg_bench2new_2d/20141124_dfg_bench2_official.zip")
HASH = "08db59605b2f60efc512d2bbc79628ea5d1cc720c0986938a16920884a0215be"


def load_reference(path=None):
    if path:
        raw = Path(path).read_bytes()
    else:
        with urlopen(URL, timeout=60) as stream:
            raw = stream.read(500000)
    if sha256(raw).hexdigest() != HASH:
        raise ValueError("Unexpected FEATFLOW archive")
    with ZipFile(BytesIO(raw)) as z:
        def series(name):
            p, = [x for x in z.namelist() if x.endswith(name+"_q2_lv6_dt4")]
            with z.open(p) as f:
                return np.loadtxt(f)
        forces, probe = series("bdforces"), series("pointvalues")
    np.testing.assert_array_equal(forces[:,1],probe[:,1])
    np.testing.assert_allclose(probe[:,12],.5)
    np.testing.assert_allclose(probe[:,13],.2,atol=2e-6)
    np.testing.assert_array_equal(probe[:,14],np.full(len(probe),2.))
    t = forces[:,1]*10  # Umean = 1, diameter = 0.1
    return t,forces[:,3:5],t,probe[:,16]


def metrics(t, forces, tp, probe):
    crossings, st = cycles(t,forces[:,1])
    active = forces[(t >= crossings[0]) & (t < crossings[-1])]
    # No free time-offset fit. Register each period at the upward lift crossing.
    phase = np.arange(128)/128
    grid = crossings[:-1,None]+phase*np.diff(crossings)[:,None]
    if grid.min()<tp[0] or grid.max()>tp[-1]:
        raise ValueError("Insufficient probe coverage")
    v = np.interp(grid.ravel(),tp,probe).reshape(grid.shape).mean(axis=0)
    return dict(periods=len(crossings)-1, st=st, cd_mean=active[:,0].mean(),
                cd_max=active[:,0].max(), cl_max=active[:,1].max(), cl_min=active[:,1].min()), v


def compare(base,path=None):
    true, wave = metrics(*load_reference(path))
    meta = json.loads((base/"manifest.json").read_text())
    skip, dt = meta["discard"], meta["frame_dt"]
    rows = [dict(method="FEATFLOW",**true,probe_phase_rmse=0.)]
    with (base/"summary.csv").open() as f:
        entries = list(csv.DictReader(f))
    for row in entries:
        name, d = row["method"], int(row["d"])
        with np.load(base/(name+".npz"),allow_pickle=False) as z:
            forces, v = z["force"],z["probe"]
        tf = (np.arange(len(forces))+.5)*dt/(2*d)
        tp = (np.arange(len(v))+1)*dt
        i = skip*2*d
        data, signal = metrics(tf[i:],forces[i:],tp,v)
        for k in ("st","cd_mean","cd_max","cl_max"):
            np.testing.assert_allclose(data[k],float(row[k]),rtol=1e-8)
        err = {k+"_relative":abs(data[k]/true[k]-1) for k in true if k!="periods"}
        rows.append(dict(method=name, **data, **err, probe_phase_rmse=np.sqrt(np.mean((wave-signal)**2))))
    write_rows(base/"dfg.csv",rows)
    print("FEATFLOW check complete",base/"dfg.csv")
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("--reference", type=Path, help="Use this local copy of the official ZIP")
    args = p.parse_args()
    compare(args.base,args.reference)
