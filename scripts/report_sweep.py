"""Plot the common accuracy gate and follow-up cycle study."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
INK,BLUE,TEAL,GOLD,RED = "#162f43","#4f7397","#087663","#ae5e16","#a92d3c"
LABELS = {"re20":"Re 20","re60":"Re 60","re80":"Re 80","re100":"Re 100",
          "re150":"Re 150","skew100":"Re 100 · skew","pulse100":"Re 100 · pulse",
          "mixed120":"Re 120 · mixed"}


def read(base,table):
    with (base/(table+".csv")).open() as f:
        return list(csv.DictReader(f))


def report(base):
    primary = read(base/"mac","summary")+read(base/"colab","summary")
    extra = read(base/"cycles","summary")
    meta = json.loads((base/"cycles"/"manifest.json").read_text())
    keys = [r["case"] for r in primary]
    y = {case:len(keys)-1-i for i,case in enumerate(keys)}
    fig,(a,b) = plt.subplots(1,2,figsize=(12,6.6))
    fig.subplots_adjust(left=.154,right=.955,wspace=.23,bottom=.21,top=.752)
    fig.text(.035,.916,"Cylinder wakes   /   what changes at a shared error tolerance?",
             weight="bold",color=INK,fontsize=18)
    fig.text(.036,.857,"Three timing rounds per method  ·  Reference grid at 60 cells per diameter",
             color=BLUE,fontsize=11)
    for ax in (a,b):
        ax.spines[:].set_visible(False)
        ax.set_yticks(list(y.values()),[LABELS[k] for k in keys] if ax is a else [])
        ax.set_ylim(-.6,len(keys)-.4)
        ax.tick_params(length=0,pad=7,colors=INK,labelsize=10)
        for u in y.values():
            ax.axhline(u,c="#e7edef",zorder=0,lw=1)
        ax.axhspan(-.5,.5,facecolor="#fff2e9",zorder=-1)
    a.set_title("Wake velocity error  (%)",loc="left",weight="bold",color=INK,pad=12)
    a.set_xlim(0,1.23)
    a.axvline(1,c=RED,ls="--",alpha=.7,lw=1.2)
    b.set_title("Uniform time / method time  (×)",loc="left",weight="bold",color=INK,pad=12)
    b.set_xlim(.7,1.94)
    b.axvline(1,color=INK,ls="--",lw=1.2)
    for row in primary:
        j = y[row["case"]]
        u,m = [100*float(row[k]) for k in ("uniform_error","adaptive_error")]
        a.plot([u,m],[j+.10,j-.10],c="#b5c7d0",zorder=1)
        a.scatter(u,j+.10,s=46,c=BLUE,marker="s",zorder=3)
        a.scatter(m,j-.10,s=48,c=TEAL if row["matched"]=="True" else RED,zorder=3)
        if row["matched"]=="True":
            b.scatter(float(row["speedup"]),j,s=46,c=TEAL,zorder=3)
        else:
            b.text(1.065,j,"Missed the velocity limit",color=RED,va="center",fontsize=10)
    for row in extra:
        if row["matched"]!="True":
            continue
        local = row["method"]=="cycle_local"
        b.scatter(float(row["speedup"]),y[row["case"]]+(-.11 if local else .11),
                  color=GOLD if local else BLUE,marker="D" if local else "^",s=44,zorder=3)
    for ax,items in [(a,[(BLUE,"s","Uniform"),(TEAL,"o","Local grid")]),
                     (b,[(TEAL,"o","Local"),(GOLD,"D","Local + cycles"),(BLUE,"^","Uniform + cycles")])]:
        for c,m,label in items:
            ax.scatter([],[],color=c,marker=m,label=label,s=42)
        ax.legend(loc="upper center",bbox_to_anchor=(.5,-.10),ncol=len(items),frameon=False,
                  fontsize=9,handletextpad=.35,columnspacing=1.1)
    fig.text(.035,.048,"Ratios above 1 indicate faster runs. Re 20 reused the base grid. The shaded row ran on Colab. Other rows ran on Mac.",
             color=INK,fontsize=10)
    fig.text(.035,.012,"Cycle points come from a separate comparison. They reconstruct skipped output frames and resume direct integration.",
             color=BLUE,fontsize=9)
    fig.savefig(base/"comparison.png",dpi=160)
    plt.close(fig)
    for r in extra:
        if r["method"]=="cycle_local":
            info = meta["cases"][r["case"]]
            full = float(r["median_s"])+info["collect_s"]+info["fit_s"]
            print(r["case"],"ratio including training and fitting",round(float(r["baseline_s"])/full,4))
    steady = [row for row in read(base/"mac","samples") if row["case"]=="re20"
              and row["method"]=="adaptive"]
    for k,value in (("drag",5.57953523384),("lift",.010618948146)):
        estimate = np.mean([float(r[k]) for r in steady])
        print(k,"Re20",estimate,"FEATFLOW relative difference",abs(estimate/value-1))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base",type=Path,nargs="?",default=ROOT/"benchmarks"/"v4")
    report(p.parse_args().base)
