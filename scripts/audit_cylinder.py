"""Recalculate scores, budgets and timings from the exported arrays and decision logs."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from wake.cylinder import cycles
from wake.cylinder_bench import SOURCES, digest


def check(v, reason):
    if not v:
        raise ValueError(reason)


def close(x, y):
    np.testing.assert_allclose(float(x),float(y),rtol=1e-7,atol=1e-12)


def audit(base):
    m = json.loads((base/"manifest.json").read_text())
    for filename in SOURCES:
        check(digest(ROOT/"wake"/filename)==m["source"][filename], "Source changed: "+filename)
    for f, h in m["results"].items():
        check(digest(base/f)==h,"Result changed: "+f)

    def read(name):
        with (base/name).open() as f:
            return list(csv.DictReader(f))

    scores, times, logs = map(read,("summary.csv","times.csv","decisions.csv"))
    policies = {"reactive","fixed","raw","world"}
    timed = {f"uniform_{d}" for d in range(m["base"],2*m["base"]+1,10)} | policies
    ref = m["reference"]
    check({r["method"] for r in scores}==timed|{ref} and len(scores)==len(timed)+1,"Methods")
    frames, skip, h = m["frames"], m["discard"], m["horizon"]
    with np.load(base/(ref+".npz")) as z:
        u, v = z["wake"][skip:].astype(float), z["probe"][skip:]
    check(u.shape==(frames-skip,29,70,2),"Unmatched grid")
    check(len(times)==m["repeats"]*len(timed),"Timing count")
    for j in range(1,m["repeats"]+1):
        subset = [r for r in times if int(r["repeat"])==j]
        check({r["method"] for r in subset}==timed,"Timing order")
        check([int(r["position"]) for r in subset]==list(range(1,len(timed)+1)),"Positions")
    for row in scores:
        key,d = row["method"],int(row["d"])
        curr = [r for r in times if r["method"]==key]
        if curr:
            for metric in ("seconds","solver_s","controller_s"):
                vals = [float(r[metric]) for r in curr]
                close(row["median_"+metric],np.median(vals))
            check(all(float(r["seconds"])>=float(r["solver_s"])+float(r["controller_s"])>0
                      for r in curr),"Timer partition")
        with np.load(base/(key+".npz"),allow_pickle=False) as z:
            a,probe,forces,masks = z["wake"],z["probe"],z["force"],z["masks"]
            planes = z["flux_planes"][skip:]
            if key=="world":
                np.testing.assert_array_equal(z["snapshots"][:,6:35,30:100],a[h-1::h])
        close(row["wake_l2"],np.linalg.norm(a[skip:]-u)/np.linalg.norm(u))
        close(row["probe_rmse"],np.sqrt(np.mean((probe[skip:]-v)**2)))
        qi,qo = [np.ascontiguousarray((p[...,0].astype(float)+1)*p[...,1]).sum(1)
                 for p in planes.transpose(2,0,1,3)]
        close(row["flux_gap"],abs(np.mean(qi-qo)/np.mean(qi)))
        check(forces.shape==(frames*2*d,2) and np.isfinite(forces).all(),"Forces")
        f = forces[skip*2*d:]
        t = (np.arange(len(f))+.5)*m["frame_dt"]/(2*d)
        ticks,st = cycles(t,f[:,1])
        close(row["st"],st)
        band = f[(t>=ticks[0]) & (t<ticks[-1])]
        close(row["cd_mean"],band[:,0].mean())
        close(row["cd_max"],band[:,0].max())
        close(row["cl_max"],band[:,1].max())

        def obstacle(n):
            x = np.arange(n)+.5-n/2
            return int((np.add.outer(x*x,x*x) <= n*n/4).sum())
        count = 22*d*(41*d//10)-obstacle(d)
        if key in policies:
            count += 2*((m["reserved_tiles"]+m["budget"])*d*d-obstacle(2*d))
            chosen = [r for r in logs if r["method"]==key]
            check(len(chosen)==len(masks)==frames//h,"Decision count")
            changes = np.any(masks[1:]!=masks[:-1],axis=(1,2)).sum()
            check(changes==int(row["remaps"]),"Remap count")
            check((changes==0)==(key=="fixed"),"Unexpected mask dynamics")
            prev = np.zeros((6,12),bool)
            for j,(r,mask) in enumerate(zip(chosen,masks)):
                check(int(r["frame"])==h*j and mask.sum()==m["budget"],"Decision or budget")
                check(r["mask"]=="".join(str(int(b)) for b in mask.flat),"Mask log")
                check(int(r["added"])==(mask & ~prev).sum(),"Regridding cost")
                if key!="raw":
                    check(not (np.diff(mask.astype(int),axis=1)>0).any(),"Front gap")
                if key in {"world","raw"}:
                    actions = [int(r[k]) for k in ("first","second")]
                    check(len(set(actions))==2 and min(actions)>=0 and max(actions)<24,"Probe budget")
                    close(r["future_probe"],probe[h*(j+1)-1])
                prev = mask
        check(count*2*d*frames==int(row["updates"]),"Cell update count")
    print(f"Verified {len(scores)} solutions, {len(times)} timings, {len(logs)} mesh decisions.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base",type=Path)
    audit(p.parse_args().base)
