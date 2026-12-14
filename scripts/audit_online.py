"""Rebuild the v0.5 comparisons from individual observations and timing rounds."""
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
from wake.study import CODE, METHODS, checksum
from wake.sweep import fingerprint


def require(value, label):
    if not value:
        raise ValueError(label)


def close(a,b):
    np.testing.assert_allclose(float(a),float(b),rtol=1e-8,atol=1e-11)


def column(rows,key):
    return np.array([float(r[key]) for r in rows])


def scores(rows):
    def rms(k):
        return np.mean((column(rows,k)-column(rows,"ref_"+k))**2)**.5
    return dict(wake_l2=np.sqrt(column(rows,"squared_error").sum()/column(rows,"squared_reference").sum()),
                drag_relative=abs(column(rows,"drag").mean()/column(rows,"ref_drag").mean()-1),
                lift_rmse=rms("lift"),probe_rmse=rms("probe"))


def audit(base, arrays=False):
    manifest = json.loads((base/"manifest.json").read_text())
    require(manifest["source"]=={n:digest(ROOT/"wake"/n) for n in CODE},"Source changed")
    if "confirmation" in manifest:
        extra = manifest["confirmation"]
        require(extra["driver"]==digest(ROOT/"scripts"/"confirm_online.py"),"Confirmation source changed")
        require(set(extra["inlets"])==set(manifest["cases"]),"Missing extra inlet")
        for case,spec in extra["inlets"].items():
            require(all(manifest["cases"][case][k]==v for k,v in spec.items()),"Incorrect inlet")
    require(manifest["limits"]==LIMITS and manifest["reference_d"]==60,"Protocol")
    methods = ("uniform30","phase","world") if manifest["replication"] else METHODS
    require(tuple(manifest["methods"])==methods,"Missing method")
    n = manifest["repeats"]
    count = len(manifest["cases"])
    require(count>0 and n>0,"Empty study")
    data = {}
    for k,expected in (("times",n*len(methods)),("scores",len(methods)),
                       ("samples",120*len(methods)),("forecast",120),("summary",1),
                       ("masks",200*sum(not m.startswith("uniform") for m in methods))):
        path = base/(k+".csv")
        require(digest(path)==manifest["results"][path.name],"Changed "+path.name)
        with path.open() as f:
            data[k] = list(csv.DictReader(f))
        require(len(data[k])==count*expected,"Row count "+k)
    for case,meta in manifest["cases"].items():
        def get(table,method=None):
            return [r for r in data[table] if r["case"]==case and
                    (method is None or r["method"]==method)]
        report, = get("summary")
        perf = {r["method"]:r for r in get("scores")}
        require(set(perf)==set(methods),"Incomplete scores")
        for j in range(1,n+1):
            order = [r for r in get("times") if int(r["repeat"])==j]
            require(sorted(r["method"] for r in order)==sorted(methods),"Repetition")
            require([int(r["position"]) for r in order]==list(range(1,len(methods)+1)),"Order")
        if arrays:
            ref = Trace.load(base/f"{case}_reference.npz")
            require(fingerprint(ref)==meta["reference_sha256"],"Reference hash")
        reference = None
        for name,row in perf.items():
            frames = get("samples",name)
            require([int(r["frame"]) for r in frames]==list(range(81,201)),"Time alignment")
            sig = np.stack([column(frames,k) for k in ("squared_reference","ref_lift","ref_drag","ref_probe")])
            if reference is None:
                reference = sig
            np.testing.assert_array_equal(sig,reference)
            values = scores(frames)
            for key,v in values.items():
                close(v,row[key])
            ok = all(0<=v<=LIMITS[k] for k,v in values.items())
            require(row["passed"]==str(ok),"Limits")
            runs = get("times",name)
            for r in runs:
                total = float(r["rollout_s"])
                cost = float(r["decision_s"])+float(r["remap_s"])
                fit = float(r["fit_s"])
                close(r["collection_s"],meta["history_s"] if name=="phase" else 0)
                close(total+float(r["collection_s"]),r["total_s"])
                close(cost+(fit if name=="world" else 0),r["control_s"])
                require(total>cost+fit>=0,"Clock")
                if name=="world":
                    require(fit>0 and int(row["increments"])==199,"Online model was not fitted")
            for key in ("total_s","rollout_s","fit_s","collection_s","control_s","decision_s","remap_s"):
                close(median(column(runs,key)),row[key])
            if not name.startswith("uniform"):
                masks = get("masks",name)
                require([int(r["frame"]) for r in masks]==list(range(200)),"Mask clock")
                bits = [r["mask"] for r in masks]
                require(all(len(s)==72 and set(s)<={"0","1"} and 16<=s.count("1")<=36 for s in bits),
                        "Refinement budget")
                close(row["mean_tiles"],sum(s.count("1") for s in bits)/200)
                changes = sum(a!=b for a,b in zip(bits,bits[1:]))
                require(changes==int(row["changes"]) and changes<int(row["checks"]),"Grid changes")
            if arrays:
                tr = Trace.load(base/f"{case}_{name}.npz")
                require(fingerprint(tr)==row["trace_sha256"],"Trace hash")
                delta = tr.wake[80:].astype(float)-ref.wake[80:]
                np.testing.assert_allclose(column(frames,"squared_error"),np.sum(delta**2,axis=(1,2,3)))
                for k in ("lift","drag","probe"):
                    np.testing.assert_allclose(column(frames,k),getattr(tr,k)[80:])
                if name=="world":
                    world = tr.wake.astype(float)
                    pred = np.load(base/f"{case}_predictions.npz",allow_pickle=False)["wake"]
                    require(checksum(pred)==row["prediction_sha256"],"Prediction hash")
        f = get("forecast")
        require([int(r["frame"]) for r in f]==list(range(81,201)),"Prediction alignment")
        np.testing.assert_allclose(column(f,"fine_energy"),reference[0])
        if arrays:
            for k,x in (("model",pred[80:].astype(float)),("hold",world[79:-1]),
                        ("linear",2*world[79:-1]-world[78:-2])):
                for suffix,y in (("",world[80:]),("_fine",ref.wake[80:].astype(float))):
                    np.testing.assert_allclose(column(f,k+suffix),np.sum((x-y)**2,axis=(1,2,3)))
        for k in ("model","hold","linear"):
            for suffix,denom in (("","energy"),("_fine","fine_energy")):
                v = np.sqrt(column(f,k+suffix).sum()/column(f,denom).sum())
                close(report[k+suffix],v)
                close(perf["world"][k+suffix],v)
        eligible = [m for m in methods if m.startswith("uniform") and perf[m]["passed"]=="True"]
        best = min(eligible,key=lambda m:float(perf[m]["total_s"])) if eligible else ""
        require(report["baseline"]==best,"Uniform baseline")
        new = perf["world"]
        ok = bool(best and new["passed"]=="True")
        strict = ok and all(float(new[k])<=float(perf[best][k]) for k in LIMITS)
        require(report["matched"]==str(ok) and report["strict"]==str(strict),"Accuracy label")
        close(report["control_saved"],1-float(new["control_s"])/float(perf["phase"]["control_s"]))
        if not strict:
            require(not report.get("strict_ratio"),"Unqualified strict ratio")
        if not ok:
            require(not report.get("tolerance_ratio"),"Ratio despite failed tolerance")
            continue
        a,b = float(perf[best]["total_s"]),float(new["total_s"])
        close(a,report["uniform_s"])
        close(b,report["world_s"])
        close(a/b,report["tolerance_ratio"])
        if strict:
            close(a/b,report["strict_ratio"])
        start = meta["spin_s"]+meta["history_s"]
        close((a+start)/(b+start),report["from_rest"])
        ratios = column(get("times",best),"total_s")/column(get("times","world"),"total_s")
        close(min(ratios),report["paired_min"])
        close(max(ratios),report["paired_max"])
        close(sum(ratios>1),report["wins"])
    print("Verified",len(data["times"]),"timings,",len(data["samples"]),"scored frames,",
          len(data["forecast"]),"next-state forecasts. Dense arrays checked:",arrays)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base",type=Path)
    p.add_argument("--arrays",action="store_true")
    args = p.parse_args()
    audit(args.base,args.arrays)
