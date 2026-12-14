"""Error-matched cylinder runs. Compare identical output windows within each case."""
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import random
from time import perf_counter, process_time

import numpy as np

from .cylinder_bench import digest, environment, write_rows
from .regimes import (CONDITIONS, LIMITS, PRIMARY, Trace, adaptive, errors,
                      factory, growth_kernel, legacy, prepare, solve)

METHODS = ("uniform20", "uniform30", "uniform40", "fixed24", "adaptive")
SOURCES = ("channel.cpp", "channel.py", "regimes.py", "sweep.py", "cylinder_bench.py",
           "cylinder.py", "local_focus.py", "phase.py", "data.py")
DISCARD = 80
FRAMES = 200


def passed(metrics):
    return all(0 <= metrics[k] <= v for k,v in LIMITS.items())


def compare(scores, times, fit_s, collect_s):
    """Suppress ratios for failed comparisons. Separate Pareto dominance from a shared gate."""
    eligible = [s for s in scores if s["method"].startswith("uniform") and s["passed"]]
    best = min(eligible, key=lambda s:s["median_s"]) if eligible else None
    new = next(s for s in scores if s["method"]=="adaptive")
    old = next(s for s in scores if s["method"]=="fixed24")
    ok = bool(best and new["passed"])
    strict = bool(ok and all(new[k] <= best[k] for k in LIMITS))
    result = dict(case=new["case"], baseline=best["method"] if best else "",
                  uniform_s=best["median_s"] if best else None, adaptive_s=new["median_s"],
                  uniform_error=best["wake_l2"] if best else None, adaptive_error=new["wake_l2"],
                  matched=ok, strict=strict, base_only=new["mean_tiles"]==0,
                  vs_fixed24=old["median_s"]/new["median_s"] if old["passed"] and new["passed"] else None)
    if ok:
        a, b = new["median_s"],best["median_s"]
        def by_round(name):
            return {r["repeat"]:r["seconds"] for r in times if r["method"]==name}
        t0, t1 = by_round(best["method"]),by_round("adaptive")
        ratios = [t0[k]/t1[k] for k in t0]
        result.update(speedup=b/a, with_fit=b/(a+fit_s),
                      with_data_and_fit=b/(a+collect_s+fit_s),
                      paired_median=float(np.median(ratios)),paired_min=min(ratios),
                      paired_max=max(ratios),wins=sum(q>1 for q in ratios))
    return result


def reference_trace(start, d, cache):
    """An optional local cache is bound to the starting field, forcing, clock and resolution."""
    initial = sha256(start.initial.tobytes()).hexdigest()
    flow = list(asdict(start.condition).values())
    if cache and cache.is_file():
        with np.load(cache,allow_pickle=False) as z:
            if not (int(z["d"])==d and float(z["t0"])==start.t0 and
                    str(z["initial_digest"])==initial and np.array_equal(z["flow"],flow) and
                    z["wake"].shape==(FRAMES,29,70,2)):
                raise ValueError("Reference configuration mismatch")
        return Trace.load(cache),True
    trace = solve(start,d,frames=FRAMES)
    if cache:
        cache.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(cache,**vars(trace),initial_digest=initial,d=d,t0=start.t0,flow=flow)
    return trace,False


def execute(start, method, frames=FRAMES):
    """Time dispatch, controller setup, integration and identical diagnostics."""
    tick = perf_counter()
    cpu = process_time()
    if method=="adaptive":
        controller = adaptive(start)
        d = 20
    elif method=="fixed24":
        controller = legacy(start)
        d = 20
    else:
        controller = None
        d = int(method.removeprefix("uniform"))
    trace = solve(start,d,controller,frames=frames,compact=method=="adaptive")
    cpu = process_time()-cpu
    trace.seconds = perf_counter()-tick
    return trace,cpu,controller


def samples(name, method, tr, ref):
    for i in range(DISCARD,FRAMES):
        x,y = tr.wake[i].astype(float),ref.wake[i].astype(float)
        yield dict(case=name,method=method,frame=i+1,squared_error=((x-y)**2).sum(),
                   squared_reference=(y**2).sum(),drag=tr.drag[i],ref_drag=ref.drag[i],
                   lift=tr.lift[i],ref_lift=ref.lift[i],probe=tr.probe[i],ref_probe=ref.probe[i])


def fingerprint(trace):
    h = sha256()
    for x in (trace.wake,trace.probe,trace.drag,trace.lift,trace.masks):
        h.update(x.tobytes())
    return h.hexdigest()


def run_case(name, out, repeats, seed, ref_d, cache, arrays, spin):
    print(f"Preparing {name}",flush=True)
    start = prepare(CONDITIONS[name], spin=spin)
    ref, reused = reference_trace(start,ref_d,cache/(name+".npz") if cache else None)
    print(f"{name}  reference D{ref_d}  cached={reused}",flush=True)
    for method in METHODS:
        execute(start,method,4)
    timings, records, fields, masks = [],{},[],[]
    rng = random.Random(seed)
    if arrays:
        ref.save(out/f"{name}_reference.npz")
    for repeat in range(1,repeats+1):
        order = list(METHODS)
        rng.shuffle(order)
        for pos,method in enumerate(order,1):
            tr,cpu,controller = execute(start,method)
            timings.append(dict(case=name,repeat=repeat,position=pos,method=method,
                                seconds=tr.seconds,cpu_s=cpu,controller_s=tr.control))
            code = fingerprint(tr)
            if repeat==1:
                metrics = errors(tr,ref,DISCARD)
                count = tr.masks.sum((1,2)) if len(tr.masks) else np.zeros(1)
                fraction = (20+count.mean())/4/(22*4.1) if len(tr.masks) else 0.
                changes = int(np.any(tr.masks[1:]!=tr.masks[:-1],axis=(1,2)).sum()) if len(tr.masks) else 0
                records[method] = dict(case=name,method=method,**metrics,passed=passed(metrics),
                                       mean_tiles=float(count.mean()),area_fraction=fraction,
                                       changes=changes,trace_sha256=code)
                fields.extend(samples(name,method,tr,ref))
                for i,mask in enumerate(tr.masks):
                    actions = getattr(controller,"actions",None)
                    a,b = actions[i] if actions else ("","")
                    masks.append(dict(case=name,method=method,frame=2*i,tiles=int(mask.sum()),
                                      first=a,second=b,mask="".join(map(str,mask.astype(int).flat))))
                if arrays:
                    tr.save(out/f"{name}_{method}.npz")
            elif records[method]["trace_sha256"]!=code:
                raise ArithmeticError(f"Non-repeatable trajectory in {name}/{method}")
            print(f"{name} {repeat}/{repeats} {method} {tr.seconds:.3f}s "
                  f"wake={records[method]['wake_l2']:.3%} pass={records[method]['passed']}",flush=True)
    for method,row in records.items():
        subset = [r for r in timings if r["method"]==method]
        values = [r["seconds"] for r in subset]
        row.update(median_s=float(np.median(values)),min_s=min(values),max_s=max(values),
                   cpu_s=float(np.median([r["cpu_s"] for r in subset])),
                   control_s=float(np.median([r["controller_s"] for r in subset])))
    scores = [records[k] for k in METHODS]
    summary = compare(scores,timings,start.fit_s,start.collect_s)
    meta = dict(**asdict(start.condition), spin=spin, samples=160, start_time=start.t0,
                variation=start.variation, phase_fit=start.atlas.model.fit_rmse if start.atlas else None,
                spin_s=start.spin_s,collect_s=start.collect_s,fit_s=start.fit_s,
                reference_sha256=fingerprint(ref), reference_s=ref.seconds, reused=reused,
                initial_sha256=sha256(start.initial.tobytes()).hexdigest())
    return summary, scores, timings, fields, masks, meta


def sweep(out, cases=PRIMARY, repeats=3, ref_d=60, seed=407, reference_cache=None,
          arrays=False, spin=1000):
    if (not cases or not set(cases)<=CONDITIONS.keys() or len(cases)!=len(set(cases))
            or repeats<1 or ref_d not in (50,60,80) or spin<400):
        raise ValueError("Invalid benchmark settings")
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Provide a new or empty output directory")
    out.mkdir(parents=True,exist_ok=True)
    t = perf_counter()
    factory()
    growth_kernel()
    compile_s = perf_counter()-t
    manifest = dict(version="0.4.0",environment=environment(), compile_s=compile_s,
                    reference_d=ref_d,frames=FRAMES,discard=DISCARD,limits=LIMITS,
                    seed=seed, repeats=repeats, methods=METHODS, cases={},
                    source={s:digest(Path(__file__).with_name(s)) for s in SOURCES})
    results = dict(summary=[],scores=[],times=[],samples=[],masks=[])
    for name in cases:
        case_seed = seed+list(CONDITIONS).index(name)
        rows,scores,times,fields,masks,meta = run_case(name,out,repeats,case_seed,ref_d,
                                                      reference_cache,arrays,spin)
        results["summary"].append(rows)
        results["scores"].extend(scores)
        results["times"].extend(times)
        results["samples"].extend(fields)
        results["masks"].extend(masks)
        manifest["cases"][name] = meta
        # Keep a complete per-case checkpoint even during long CPU sweeps.
        for key,table in results.items():
            write_rows(out/(key+".csv"),table)
        manifest["results"] = {p.name:digest(p) for p in sorted(out.glob("*.csv"))}
        (out/"manifest.json").write_text(json.dumps(manifest,indent=2,allow_nan=False)+"\n")
        print("Case summary",rows,flush=True)
    return results["summary"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--cases",nargs="+",choices=tuple(CONDITIONS),default=PRIMARY)
    p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--ref-d",type=int,default=60,choices=(50,60,80))
    p.add_argument("--spin",type=int,default=1000)
    p.add_argument("--reference-cache",type=Path)
    p.add_argument("--arrays",action="store_true")
    p.add_argument("--cache",help=argparse.SUPPRESS)
    opts = vars(p.parse_args())
    opts.pop("cache")
    sweep(**opts)


if __name__=="__main__":
    main()
