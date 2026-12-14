"""Additional matched comparisons for stationary inlets with periodic wakes."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import random
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from wake.cylinder_bench import digest, environment, write_rows
from wake.recurrence import accelerated
from wake.regimes import CONDITIONS, LIMITS, errors, prepare
from wake.sweep import (SOURCES, execute, fingerprint, passed, reference_trace, samples)

CASES = ("re60","re80","re100","re150","skew100")
METHODS = ("uniform30","adaptive","cycle30","cycle_local")


def study(out, cases=CASES, repeats=3, reference_cache=None, arrays=False):
    if repeats<1 or len(set(cases))!=len(cases) or not set(cases)<=set(CASES):
        raise ValueError("Invalid run configuration")
    out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("Provide an empty output directory")
    sources = [ROOT/"wake"/n for n in (*SOURCES,"recurrence.py")]+[Path(__file__).resolve()]
    meta = dict(environment=environment(),repeats=repeats,seed=184,limits=LIMITS,
                cases={},methods=METHODS,reference_d=60,
                source={str(p.relative_to(ROOT)):digest(p) for p in sources})
    rows, timings, fields, summary = [],[],[],[]
    for case in cases:
        print("Starting cycle study",case,flush=True)
        start = prepare(CONDITIONS[case])
        ref,reused = reference_trace(start,60,reference_cache/(case+".npz") if reference_cache else None)
        meta["cases"][case] = dict(reference_sha256=fingerprint(ref),cached=reused,
                                    fit_s=start.fit_s,collect_s=start.collect_s,spin_s=start.spin_s)
        for name in ("adaptive","uniform30"):
            execute(start,name,4)
        rng = random.Random(meta["seed"]+CASES.index(case))
        data = {}
        for repeat in range(1,repeats+1):
            order = list(METHODS)
            rng.shuffle(order)
            for pos,name in enumerate(order,1):
                jump = None
                tick = perf_counter()
                if name.startswith("cycle"):
                    trace,jump = accelerated(start,local=name=="cycle_local")
                else:
                    trace,_,_ = execute(start,name)
                seconds = perf_counter()-tick
                timings.append(dict(case=case,method=name,repeat=repeat,position=pos,seconds=seconds))
                code = fingerprint(trace)
                if repeat==1:
                    sc = errors(trace,ref)
                    report = asdict(jump) if jump else dict(after=0,frames=0,cycles=0,skipped_steps=0)
                    data[name] = dict(case=case,method=name,**sc,passed=passed(sc),**report,trace_sha256=code)
                    fields.extend(samples(case,name,trace,ref))
                    if arrays:
                        trace.save(out/f"{case}_{name}.npz")
                elif code!=data[name]["trace_sha256"]:
                    raise ArithmeticError("Different outputs across timed repetitions")
                print(case,repeat,name,round(seconds,3),f"wake {data[name]['wake_l2']:.3%}",
                      "reconstructed",data[name]["frames"],flush=True)
        for name in METHODS:
            t = [r["seconds"] for r in timings if r["case"]==case and r["method"]==name]
            data[name].update(median_s=float(np.median(t)),min_s=min(t),max_s=max(t))
            rows.append(data[name])
        baseline = data["uniform30"]
        for key in ("cycle_local","cycle30"):
            a = data[key]
            ok = baseline["passed"] and a["passed"]
            strict = ok and all(a[k]<=baseline[k] for k in LIMITS)
            paired = [next(r["seconds"] for r in timings if r["case"]==case and
                           r["repeat"]==j and r["method"]=="uniform30")/
                      next(r["seconds"] for r in timings if r["case"]==case and
                           r["repeat"]==j and r["method"]==key) for j in range(1,repeats+1)]
            cost = start.fit_s if key=="cycle_local" else 0
            summary.append(dict(case=case,method=key,baseline_s=baseline["median_s"],
                                median_s=a["median_s"],matched=ok,strict=strict,frames=a["frames"],
                                speedup=baseline["median_s"]/a["median_s"] if ok else None,
                                with_fit=baseline["median_s"]/(a["median_s"]+cost) if ok else None,
                                paired_min=min(paired) if ok else None,paired_max=max(paired) if ok else None,
                                wins=sum(q>1 for q in paired) if ok else None))
        for name,table in (("scores",rows),("times",timings),("samples",fields),("summary",summary)):
            write_rows(out/(name+".csv"),table)
        meta["results"]={p.name:digest(p) for p in sorted(out.glob("*.csv"))}
        (out/"manifest.json").write_text(json.dumps(meta,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--cases",nargs="+",choices=CASES,default=CASES)
    p.add_argument("--reference-cache",type=Path)
    p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--arrays",action="store_true")
    study(**vars(p.parse_args()))
