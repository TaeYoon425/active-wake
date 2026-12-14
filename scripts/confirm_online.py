"""Two extra unseen speed-and-skew traces at the Reynolds numbers with strict gains."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from wake.cylinder_bench import digest
from wake.driven import CASES, Inlet
from wake.study import benchmark

ADDITIONAL = {"new60":Inlet(60,"random",26061), "new80":Inlet(80,"random",26081)}


def confirm(out, arrays=False):
    if set(CASES).intersection(ADDITIONAL):
        raise RuntimeError("Duplicate cases")
    CASES.update(ADDITIONAL)
    try:
        benchmark(out,tuple(ADDITIONAL),repeats=3,arrays=arrays)
    finally:
        for name in ADDITIONAL:
            del CASES[name]
    path = out/"manifest.json"
    manifest = json.loads(path.read_text())
    manifest["confirmation"] = dict(driver=digest(Path(__file__)),
                                     inlets={k:asdict(v) for k,v in ADDITIONAL.items()})
    path.write_text(json.dumps(manifest,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--arrays",action="store_true")
    confirm(**vars(p.parse_args()))
