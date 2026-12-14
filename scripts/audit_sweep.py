"""Audit full and cycle-jump studies from their tracked per-frame diagnostics."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from wake.cylinder_bench import digest
from wake.regimes import LIMITS, Trace
from wake.sweep import fingerprint


def check(value, message):
    if not value:
        raise ValueError(message)


def close(x,y):
    np.testing.assert_allclose(float(x),float(y),rtol=1e-8,atol=1e-11)


def read(base,name):
    with (base/(name+".csv")).open() as f:
        return list(csv.DictReader(f))


def recompute(series):
    def values(key):
        return np.array([float(r[key]) for r in series])
    def rms(key):
        return np.mean((values(key)-values("ref_"+key))**2)**.5
    return dict(wake_l2=np.sqrt(values("squared_error").sum()/values("squared_reference").sum()),
                drag_relative=abs(values("drag").mean()/values("ref_drag").mean()-1),
                lift_rmse=rms("lift"),probe_rmse=rms("probe"))


def audit(base):
    manifest = json.loads((base/"manifest.json").read_text())
    cycle = "cycle_local" in manifest["methods"]
    mixed = "coverage80" in manifest["methods"]
    if mixed:
        check(digest(ROOT/"scripts"/"mixed_inlet.py")==manifest["script"],"Mixed-inlet script changed")
    for name,h in manifest["source"].items():
        check(digest((ROOT if cycle else ROOT/"wake")/name)==h,"Source differs "+name)
    for name,h in manifest["results"].items():
        check(digest(base/name)==h,"Results differ "+name)
    check(manifest["limits"]==LIMITS,"Limits changed")
    scores, timings, fields, report = [read(base,k) for k in ("scores","times","samples","summary")]
    masks = [] if cycle or mixed else read(base,"masks")
    n = manifest["repeats"]
    methods = manifest["methods"]
    total = len(manifest["cases"])*len(methods)
    check(len(scores)==total and len(timings)==total*n and len(fields)==total*120,"Count mismatch")
    check(len(report)==len(manifest["cases"])*(2 if cycle or mixed else 1),"Summary count")
    arrays = 0
    for case,info in manifest["cases"].items():
        rows = {r["method"]:r for r in scores if r["case"]==case}
        check(sorted(rows)==sorted(methods),"Missing grid")
        runs = [r for r in timings if r["case"]==case]
        for j in range(1,n+1):
            seq = [r for r in runs if int(r["repeat"])==j]
            check(sorted(r["method"] for r in seq)==sorted(methods),"Missing repetition")
            check([int(r["position"]) for r in seq]==list(range(1,len(methods)+1)),"Position")
        ref = None
        for method,row in rows.items():
            s = [r for r in fields if r["case"]==case and r["method"]==method]
            check([int(r["frame"]) for r in s]==list(range(81,201)),"Scoring interval")
            signals = [[float(r[k]) for k in ("squared_reference","ref_drag","ref_lift","ref_probe")]
                       for r in s]
            if ref is None:
                ref = signals
            check(signals==ref,"Methods used different references")
            err = recompute(s)
            for k,v in err.items():
                close(v,row[k])
            passed = all(0<=err[k]<=limit for k,limit in LIMITS.items())
            check(str(passed)==row["passed"],"Incorrect accuracy gate")
            t = [float(r["seconds"]) for r in runs if r["method"]==method]
            check(len(t)==n and min(t)>0,"Timing count")
            close(median(t),row["median_s"])
            close(min(t),row["min_s"])
            close(max(t),row["max_s"])
            if cycle and int(row["cycles"]):
                check(float(row["field_mismatch"])<=.0045 and float(row["signal_mismatch"])<=.008,
                      "Jump without a close recurrence")
                steps = 40 if method=="cycle_local" else 60
                check(int(row["skipped_steps"])==round(float(row["lag"])*int(row["cycles"])*steps),
                      "Fractional step alignment")
                check(int(row["frames"])==int(row["skipped_steps"])//steps,"Gap length")
                check(int(row["after"])+int(row["frames"])<=190,"Missing direct tail")
            if not cycle and not mixed:
                chosen = [r for r in masks if r["case"]==case and r["method"]==method]
                active = method=="fixed24" or (method=="adaptive" and info["phase_fit"] is not None)
                check(len(chosen)==(100 if active else 0),"Mesh log count")
                count = []
                for j,r in enumerate(chosen):
                    mask = r["mask"]
                    check(int(r["frame"])==2*j and len(mask)==72 and set(mask)<={"0","1"},"Mask")
                    tiles = mask.count("1")
                    check(tiles==int(r["tiles"]) and 16<=tiles<=36,"Tile count")
                    if method=="fixed24":
                        check(tiles==24,"Fixed budget")
                    else:
                        a,b = int(r["first"]),int(r["second"])
                        check(0<=a<24 and 0<=b<24 and a!=b,"Sensor budget")
                    count.append(tiles)
                close(np.mean(count) if active else 0,row["mean_tiles"])
                close((20+np.mean(count))/360.8 if active else 0,row["area_fraction"])
                check(sum(a["mask"]!=b["mask"] for a,b in zip(chosen,chosen[1:]))==int(row["changes"]),
                      "Regrid count")
            path = base/f"{case}_{method}.npz"
            if path.exists():
                raw = Trace.load(path)
                check(fingerprint(raw)==row["trace_sha256"],"Trace checksum")
                for k in ("probe","lift","drag"):
                    np.testing.assert_allclose(getattr(raw,k)[80:],[float(r[k]) for r in s])
                reference_file = base/f"{case}_reference.npz"
                if reference_file.exists():
                    fine = Trace.load(reference_file)
                    check(fingerprint(fine)==info["reference_sha256"],"Reference checksum")
                    delta = raw.wake[80:].astype(float)-fine.wake[80:]
                    np.testing.assert_allclose(np.sum(delta**2,axis=(1,2,3)),
                                               [float(r["squared_error"]) for r in s])
                arrays += 1
        acceptable = [m for m in methods if m.startswith("uniform") and rows[m]["passed"]=="True"]
        best = min(acceptable,key=lambda m:float(rows[m]["median_s"])) if acceptable else ""
        checks = ("cycle_local","cycle30") if cycle else ("adaptive",)
        for key in (("coverage70","coverage80") if mixed else checks):
            line, = [r for r in report if r["case"]==case and r.get("method","adaptive")==key]
            if not cycle and not mixed:
                check(best==line["baseline"],"Wrong baseline")
            good = bool(best and rows[key]["passed"]=="True")
            strict = good and all(float(rows[key][k])<=float(rows[best][k]) for k in LIMITS)
            check(line["matched"]==str(good) and line["strict"]==str(strict),"Comparison labels")
            if not good:
                check(not line.get("speedup"),"Speedup published for failed gate")
                continue
            a = float(rows[key]["median_s"])
            b = float(rows[best]["median_s"])
            close(b/a,line["speedup"])
            close(b/(a+(0 if key=="cycle30" else info["fit_s"])),line["with_fit"])
            if not cycle and not mixed:
                close(b/(a+info["fit_s"]+info["collect_s"]),line["with_data_and_fit"])
            if mixed:
                continue
            def times(name):
                return {r["repeat"]:float(r["seconds"]) for r in runs if r["method"]==name}
            x,y = times(best),times(key)
            ratios = [v/y[k] for k,v in x.items()]
            close(min(ratios),line["paired_min"])
            close(max(ratios),line["paired_max"])
            check(sum(q>1 for q in ratios)==int(line["wins"]),"Win count")
    print(f"Verified {total} solutions, {len(timings)} timings, {len(fields)} frames and {arrays} raw traces.")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base",type=Path)
    audit(p.parse_args().base)
