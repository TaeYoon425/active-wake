"""Post hoc coverage experiment. Fit on history, then retest in a later window."""
import argparse
from pathlib import Path
import json
import random
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from wake.cylinder_bench import digest, environment, write_rows
from wake.regimes import CONDITIONS, LIMITS, PredictiveGrid, errors, prepare, solve
from wake.sweep import SOURCES, fingerprint, passed, reference_trace, samples


def study(out, reference_cache=None, repeats=3):
    out.mkdir(exist_ok=True,parents=True)
    if any(out.iterdir()) or repeats<1:
        raise ValueError("Use an empty directory and positive repetition count")
    methods = ("uniform30","coverage70","coverage80")
    meta = dict(environment=environment(),methods=methods,repeats=repeats,limits=LIMITS,
                source={s:digest(ROOT/"wake"/s) for s in SOURCES},script=digest(Path(__file__)),
                cases={},reference_d=60)
    tables = dict(scores=[],times=[],samples=[],summary=[])
    for spin,case in ((1300,"calibration"),(1700,"later")):
        print("Preparing",case,flush=True)
        start = prepare(CONDITIONS["mixed120"],spin=spin)
        path = reference_cache/f"mixed{spin}.npz" if reference_cache else None
        ref,reuse = reference_trace(start,60,path)
        meta["cases"][case]=dict(spin=spin,fit_s=start.fit_s,collect_s=start.collect_s,
            phase_fit=start.atlas.model.fit_rmse,reference_sha256=fingerprint(ref),cached=reuse)
        rng = random.Random(271+spin)
        scores = {}
        for repeat in range(repeats+1):
            order=list(methods)
            rng.shuffle(order)
            for pos,key in enumerate(order,1):
                tick=perf_counter()
                policy = None if key=="uniform30" else PredictiveGrid(start,int(key[-2:])/100)
                tr = solve(start,20 if policy else 30,policy,frames=200 if repeat else 4)
                elapsed = perf_counter()-tick
                if not repeat:
                    continue
                tables["times"].append(dict(case=case,repeat=repeat,position=pos,method=key,seconds=elapsed))
                if repeat==1:
                    e = errors(tr,ref)
                    scores[key] = dict(case=case,method=key,**e,passed=passed(e),
                        mean_tiles=float(tr.masks.sum((1,2)).mean()) if policy else 0.,
                        trace_sha256=fingerprint(tr))
                    tables["samples"].extend(samples(case,key,tr,ref))
                elif scores[key]["trace_sha256"]!=fingerprint(tr):
                    raise ArithmeticError("Unstable repetition")
                print(case,repeat,key,elapsed,scores[key]["wake_l2"],flush=True)
        for key in methods:
            t = [r["seconds"] for r in tables["times"] if r["case"]==case and r["method"]==key]
            scores[key].update(median_s=float(np.median(t)),min_s=min(t),max_s=max(t))
            tables["scores"].append(scores[key])
        base = scores["uniform30"]
        for key in methods[1:]:
            a = scores[key]
            ok = a["passed"] and base["passed"]
            strict = ok and all(a[k]<=base[k] for k in LIMITS)
            tables["summary"].append(dict(case=case,method=key,matched=ok,strict=strict,
                speedup=base["median_s"]/a["median_s"] if ok else None,
                with_fit=base["median_s"]/(a["median_s"]+start.fit_s) if ok else None))
        for key,data in tables.items():
            write_rows(out/f"{key}.csv",data)
        meta["results"] = {p.name:digest(p) for p in sorted(out.glob("*.csv"))}
        (out/"manifest.json").write_text(json.dumps(meta,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--reference-cache",type=Path)
    p.add_argument("--repeats",type=int,default=3)
    study(**vars(p.parse_args()))
