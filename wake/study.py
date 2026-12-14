"""Training-inclusive benchmarks for nonrepeating, externally driven cylinder wakes."""
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import random
from statistics import median
from time import perf_counter

import numpy as np

from .cylinder_bench import digest, environment, write_rows
from .driven import CASES
from .live import develop, rollout, warmup
from .regimes import LIMITS, Trace, errors
from .sweep import SOURCES, fingerprint, passed, samples

ROOT = Path(__file__).parent
CODE = (*SOURCES,"unsteady.cpp","driven.py","online.py","live.py","study.py")
METHODS = ("uniform20","uniform30","uniform40","phase","live","world")
CACHE_SOURCES = ("unsteady.cpp","channel.cpp","driven.py","live.py","channel.py")


def checksum(a):
    return sha256(a.tobytes()).hexdigest()


def reference(start, case, cache):
    if cache is None:
        return rollout(start,"uniform60").trace,False
    cache.mkdir(exist_ok=True,parents=True)
    path, metadata = cache/(case+".npz"),cache/(case+".json")
    config = dict(initial=checksum(start.initial),source={k:digest(ROOT/k) for k in CACHE_SOURCES})
    if metadata.exists() or path.exists():
        data = json.loads(metadata.read_text())
        ref = Trace.load(path)
        if dict(config,result=fingerprint(ref))!=data:
            raise ValueError("Stale reference, choose an empty cache")
        return ref,True
    ref = rollout(start,"uniform60").trace
    ref.save(path)
    metadata.write_text(json.dumps(dict(config,result=fingerprint(ref)),indent=2)+"\n")
    return ref,False


def forecasts(case, tr, predicted, ref):
    """Keep sums per frame so relative L2 can be recomputed without dense arrays."""
    def power(x):
        return float(np.sum(x*x))
    for i in range(80,200):
        truth = tr.wake[i].astype(float)
        fine = ref.wake[i].astype(float)
        previous = tr.wake[i-1].astype(float)
        row = dict(case=case,frame=i+1,energy=power(truth),fine_energy=power(fine))
        for key,guess in (("hold",previous),("linear",2*previous-tr.wake[i-2]),
                          ("model",predicted[i].astype(float))):
            row[key] = power(guess-truth)
            row[key+"_fine"] = power(guess-fine)
        yield row


def skill(series):
    result = {}
    for key in ("hold","linear","model"):
        for suffix,base in (("","energy"),("_fine","fine_energy")):
            e = sum(r[key+suffix] for r in series)
            result[key+suffix] = float(np.sqrt(e/sum(r[base] for r in series)))
    return result


def comparison(case, scores, times, spin):
    by_name = {r["method"]:r for r in scores}
    qualifying = [r for r in scores if r["method"].startswith("uniform") and r["passed"]]
    base = min(qualifying,key=lambda r:r["total_s"]) if qualifying else None
    world,phase = by_name["world"],by_name["phase"]
    good = bool(base and world["passed"])
    strict = bool(good and all(world[k]<=base[k] for k in LIMITS))
    row = dict(case=case,baseline=base["method"] if base else "",matched=good,strict=strict,
               uniform_s=base["total_s"] if base else None,world_s=world["total_s"],
               control_s=world["control_s"],old_control_s=phase["control_s"],
               control_saved=1-world["control_s"]/phase["control_s"],
               **{k:world[k] for k in ("model","hold","linear","model_fine","hold_fine","linear_fine")})
    if good:
        def paired(m):
            return {r["repeat"]:r["total_s"] for r in times if r["method"]==m}
        x,y = paired(base["method"]),paired("world")
        ratios = [x[k]/y[k] for k in x]
        a,b = base["total_s"],world["total_s"]
        row.update(tolerance_ratio=a/b,strict_ratio=a/b if strict else None,
                   from_rest=(spin+a)/(spin+b),paired_min=min(ratios),
                   paired_max=max(ratios),wins=sum(r>1 for r in ratios))
    return row


def benchmark(out, cases=tuple(CASES), repeats=3, reference_cache=None, arrays=False,
              replication=False):
    if (not cases or repeats<1 or len(set(cases))!=len(cases)
            or not set(cases).issubset(CASES)):
        raise ValueError("Select valid, distinct cases and a positive round count")
    out = Path(out)
    out.mkdir(exist_ok=True,parents=True)
    if any(out.iterdir()):
        raise FileExistsError("Choose a new output directory")
    methods = ("uniform30","phase","world") if replication else METHODS
    t = perf_counter()
    warmup()
    compile_s = perf_counter()-t
    info = dict(version="0.5.0",source={k:digest(ROOT/k) for k in CODE},
                repeats=repeats,seed=1583,environment=environment(),cases={},
                reference_d=60,frames=200,discard=80,compile_s=compile_s,
                limits=LIMITS,methods=methods,replication=replication)
    tables = dict(summary=[],scores=[],times=[],samples=[],forecast=[],masks=[])
    for case in cases:
        print("Preparing",case,flush=True)
        start = develop(CASES[case])
        ref,reused = reference(start,case,reference_cache)
        print("Uniform 60 reference ready",case,round(ref.seconds,3),"s",flush=True)
        if arrays:
            ref.save(out/f"{case}_reference.npz")
        meta = dict(**asdict(start.case),spin_s=start.spin_s,history_s=start.collect_s,
                    initial_sha256=checksum(start.initial),reference_sha256=fingerprint(ref),
                    reference_s=ref.seconds,cached=reused)
        info["cases"][case] = meta
        for method in methods:
            rollout(start,method,9)
        rng = random.Random(info["seed"]+list(CASES).index(case))
        scores,times = {},[]
        for repeat in range(1,repeats+1):
            order = list(methods)
            rng.shuffle(order)
            for pos,method in enumerate(order,1):
                tick = perf_counter()
                run = rollout(start,method)
                elapsed = perf_counter()-tick
                tr = run.trace
                times.append(dict(case=case,method=method,repeat=repeat,position=pos,
                                  rollout_s=elapsed,fit_s=run.fit_s,collection_s=run.collection_s,
                                  control_s=tr.control,decision_s=run.decision_s,remap_s=run.remap_s,
                                  total_s=elapsed+run.collection_s))
                h,hp = fingerprint(tr),checksum(run.predictions)
                if repeat==1:
                    values = errors(tr,ref)
                    row = dict(case=case,method=method,**values,passed=passed(values),
                               trace_sha256=h,prediction_sha256=hp,checks=run.checks,
                               changes=run.changes,increments=run.updates)
                    tables["samples"].extend(samples(case,method,tr,ref))
                    if len(tr.masks):
                        row["mean_tiles"] = float(tr.masks.sum((1,2)).mean())
                        for i,mask in enumerate(tr.masks):
                            tables["masks"].append(dict(case=case,method=method,frame=i,
                                mask="".join(map(str,mask.astype(int).flat))))
                    if method=="world":
                        series = list(forecasts(case,tr,run.predictions,ref))
                        tables["forecast"].extend(series)
                        row.update(skill(series))
                        if arrays:
                            np.savez_compressed(out/f"{case}_predictions.npz",wake=run.predictions)
                    scores[method] = row
                    if arrays:
                        tr.save(out/f"{case}_{method}.npz")
                elif h!=scores[method]["trace_sha256"] or hp!=scores[method]["prediction_sha256"]:
                    raise ArithmeticError("Different numerical results on repeat")
                print(case,repeat,method,round(times[-1]["total_s"],3),
                      f"wake={scores[method]['wake_l2']:.3%}",flush=True)
        for name in methods:
            rows = [r for r in times if r["method"]==name]
            for key in ("total_s","rollout_s","decision_s","control_s","fit_s","collection_s","remap_s"):
                scores[name][key] = median(r[key] for r in rows)
        records = [scores[m] for m in methods]
        summary = comparison(case,records,times,start.spin_s+start.collect_s)
        tables["times"].extend(times)
        tables["scores"].extend(records)
        tables["summary"].append(summary)
        for name,rows in tables.items():
            write_rows(out/(name+".csv"),rows)
        info["results"] = {p.name:digest(p) for p in sorted(out.glob("*.csv"))}
        (out/"manifest.json").write_text(json.dumps(info,indent=2,allow_nan=False)+"\n")
        print("Result",summary,flush=True)
    return tables["summary"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--cases",nargs="+",choices=tuple(CASES),default=tuple(CASES))
    p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--arrays",action="store_true")
    p.add_argument("--reference-cache",type=Path)
    p.add_argument("--replication",action="store_true",help="Retest uniform30, phase and world only")
    p.add_argument("--cache",help=argparse.SUPPRESS)
    args = vars(p.parse_args())
    args.pop("cache")
    benchmark(**args)


if __name__=="__main__":
    main()
