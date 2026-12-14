"""Verify the greedy policy with a second driver and isolate the phase forecast.

Run this directly on the host that produced the supplied reference archive.
Only error metrics are compared. The independent driver omits force diagnostics.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from wake.channel import Channel
from wake.cylinder import common_field, prelude
from wake.cylinder_bench import digest, write_rows
from wake.local_focus import HISTORY, LEAD, LocalFocus, detail, mask_for, reference, select, target


def evaluate(start, d, budget, n, mode):
    phase = LocalFocus(start.atlas,"raw",budget)
    history = list(start.history)
    prev, old = None, None
    fields, probes, masks, snapshots = [], [], [], []
    with Channel(d,start.field) as sim:
        state = sim.field()
        for i in range(n):
            if i%LEAD==0:
                if mode=="raw":
                    new,_ = phase.decide(history[-HISTORY:],state)
                elif mode=="live":
                    now = detail(state)
                    risk = now if prev is None else now+np.maximum(now-prev,0)
                    prev = now
                    # Match the raw policy's growth rule and persistence bonus.
                    new = select(risk if old is None else risk*(1+.08*old),budget)
                elif mode=="mean":
                    new = select(start.atlas.average,budget)
                else:
                    raise ValueError(mode)
                if old is None or not np.array_equal(new,old):
                    sim.refine(mask_for(d,new),start.field if old is None else None)
                masks.append(new)
                old = new
            history.append(reference(state))
            sim.advance()
            state = sim.field()
            probes.append(target(state))
            fields.append(common_field(state)[6:35,30:100,1:])
            if mode == "raw" and i%LEAD == LEAD-1:
                snapshots.append(state[:,:14*d,1:].copy())
    return np.array(fields), np.array(probes), np.array(masks), np.array(snapshots)


def compare(base):
    conf = json.loads((base/"manifest.json").read_text())
    skip = conf["discard"]
    for key in (conf["reference"],"raw"):
        filename = key+".npz"
        if digest(base/filename)!=conf["results"][filename]:
            raise ValueError("Result mismatch")
    with np.load(base/(conf["reference"]+".npz")) as z:
        ref, q = z["wake"][skip:].astype(float), z["probe"][skip:]
    start = prelude(conf["base"],conf["spin"],conf["samples"])
    data, trace = [], []
    for mode in ("raw","live","mean"):
        u,v,maps,snapshots = evaluate(start,conf["base"],conf["budget"],conf["frames"],mode)
        if mode=="raw":
            with np.load(base/"raw.npz") as z:
                np.testing.assert_array_equal(z["masks"],maps)
                np.testing.assert_allclose(z["wake"],u,atol=1e-6)
                np.testing.assert_allclose(z["probe"],v,atol=1e-6)
            np.savez_compressed(base/"raw_wide.npz",snapshots=snapshots)
        record = dict(policy=mode,reference=conf["reference"],budget=conf["budget"],
                      wake_l2=np.linalg.norm(u[skip:]-ref)/np.linalg.norm(ref),
                      probe_rmse=np.sqrt(np.mean((v[skip:]-q)**2)),
                      remaps=int(np.any(maps[1:]!=maps[:-1],axis=(1,2)).sum()))
        print(record,flush=True)
        data.append(record)
        for i,mask in enumerate(maps):
            trace.append(dict(policy=mode,frame=i*LEAD,mask="".join(str(int(b)) for b in mask.flat)))
    write_rows(base/"ablation.csv",data)
    write_rows(base/"ablation_masks.csv",trace)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base",type=Path)
    compare(p.parse_args().base)
