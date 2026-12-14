"""Build a timing comparison, two flow snapshots and a self-contained mesh viewer."""
import argparse
import base64
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, Rectangle
import numpy as np

INK, MUTED, GREEN = "#132c3c", "#536778", "#00765b"
CMAP = LinearSegmentedColormap.from_list("curl",["#143b83","#5b9bd2","#f7f8f4","#ed8c65","#9e223e"])


def csv_rows(base,name):
    with (base/name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def comparison(base):
    info = json.loads((base/"manifest.json").read_text())
    rows = {r["method"]:r for r in csv_rows(base,"summary.csv")}
    keys = [k for k in rows if k.startswith("uniform") and k!=info["reference"]]
    keys = sorted(keys,key=lambda k:int(rows[k]["d"]))+["fixed","reactive","world","raw"]
    labels = {"fixed":"Fixed front","reactive":"Reactive front","world":"Predictive front",
              "raw":"Predictive growth"}
    names = [labels.get(k,k.replace("uniform_","Uniform  ")) for k in keys]
    y = np.arange(len(keys))[::-1]
    colors = [GREEN if k=="raw" else "#6288aa" if k.startswith("uniform") else "#829e99" for k in keys]
    fig,axes = plt.subplots(1,2,figsize=(11,4.65))
    fig.subplots_adjust(left=.21,right=.965,bottom=.14,top=.79,wspace=.13)
    fig.text(.034,.916,"Cylinder wake   /   accuracy and runtime",fontsize=18,weight="bold",color=INK)
    ref = rows[info["reference"]]["d"]
    note = f"Re = 100    ·    uniform labels in cells per diameter    ·    reference {ref}    ·    {info['repeats']} timed run(s) per method"
    fig.text(.035,.844,note,color=MUTED,fontsize=10)
    for col,(ax,key,label,scale) in enumerate(zip(axes,["wake_l2","median_seconds"],
                  ["Wake velocity error  (%)","Elapsed time  (s)"],[100,1])):
        x = np.array([float(rows[k][key])*scale for k in keys])
        ax.barh(y,x,height=.46,color=colors)
        if col:
            for k,i in zip(keys,y):
                lo,hi = (float(rows[k][v]) for v in ("min_s","max_s"))
                ax.plot([lo,hi],[i,i],lw=1.6,color=INK,marker="|",ms=6)
        lim = max(x) if not col else max(float(rows[k]["max_s"]) for k in keys)
        for k,i,value in zip(keys,y,x):
            end = value if not col else float(rows[k]["max_s"])
            ax.text(end+.024*lim,i,f"{value:.3f}" if not col else f"{value:.2f}",
                    va="center",color=INK,fontsize=10,weight="bold" if k=="raw" else "normal")
        ax.set_yticks(y,names if not col else [])
        if not col:
            ax.get_yticklabels()[-1].set_color(GREEN)
            ax.get_yticklabels()[-1].set_weight("bold")
        ax.set_xlim(0,1.23*lim)
        ax.tick_params(length=0,labelsize=10,pad=7,colors=INK)
        ax.set_title(label,loc="left",fontsize=11,weight="bold",color=INK,pad=5)
        ax.set_axisbelow(True)
        ax.grid(axis="x",color="#e3e9ed",lw=.8)
        ax.spines[:].set_visible(False)
    fig.text(.034,.025,"Lower is better on both axes. Bars show median time. Lines show the full range.",fontsize=9,color=MUTED)
    fig.savefig(base/"comparison.png",dpi=175)
    plt.close(fig)


def tiles(mask):
    yield (1,1,2.5,2)
    for row,col in np.argwhere(mask):
        yield (3.5+.5*col,.5+.5*row,.5,.5)


def mesh(base):
    meta = json.loads((base/"manifest.json").read_text())
    with np.load(base/"raw_wide.npz") as z:
        field = z["snapshots"]
    with np.load(base/"raw.npz") as z:
        masks = z["masks"]
    d = meta["base"]
    w = d*(np.gradient(field[...,1],axis=2)-np.gradient(field[...,0],axis=1))
    log = [r for r in csv_rows(base,"decisions.csv") if r["method"]=="raw"]
    dt = meta["horizon"]*meta["frame_dt"]
    times = np.arange(1,len(w)+1)*dt
    idx = meta["discard"]//meta["horizon"]
    j = min(idx+int(round(.5/(meta["inferred_st"]*dt))),len(w)-1)
    fig,axes = plt.subplots(2,1,figsize=(11.4,7.7))
    fig.subplots_adjust(left=.06,right=.90,bottom=.09,top=.863,hspace=.23)
    fig.text(.04,.941,"Where the model refines the wake",fontsize=19,color=INK,weight="bold")
    fig.text(.041,.899,"Green outlines mark the fine grid. Dots mark the two probe choices at the start of each interval.",
             color=MUTED,fontsize=10)
    for ax,k in zip(axes,(idx,j)):
        im = ax.imshow(w[k],origin="lower",extent=[0,14,0,4.1],vmin=-5,vmax=5,cmap=CMAP,
                       interpolation="bilinear",aspect="equal")
        for x,y,b,h in tiles(masks[k]):
            ax.add_patch(Rectangle((x,y),b,h,edgecolor=GREEN,fill=False,lw=1.15))
        ax.add_patch(Circle((2,2),.5,color=INK))
        for a in ["first","second"]:
            x,y,_ = meta["actions"][int(log[k][a])]
            ax.scatter(x,y,s=46,facecolor="#ffd760",edgecolor=INK,zorder=3)
        ax.set(xlim=(0,14),ylim=(0,4.1),ylabel="y / D",yticks=[0,1,2,3,4])
        ax.text(.985,.91,f"t* = {times[k]:.1f}",transform=ax.transAxes,ha="right",
                va="top",weight="bold",color=INK,bbox=dict(facecolor="white",edgecolor="none",alpha=.94))
        ax.tick_params(length=0,colors=INK)
        ax.spines[:].set_visible(False)
    axes[-1].set_xlabel("x / D",color=INK)
    cax = fig.add_axes([.907,.13,.011,.697])
    cb = fig.colorbar(im,cax=cax,ticks=[-5,-2.5,0,2.5,5])
    cb.set_label("Vorticity   ωD / U",color=INK)
    cb.outline.set_visible(False)
    fig.savefig(base/"wake.png",dpi=170)
    plt.close(fig)
    template = Path(__file__).with_name("viewer.html").read_text()
    normalized = np.rint((np.clip(w,-5,5)+5)*25.5).astype(np.uint8)
    payload = dict(width=w.shape[2],height=w.shape[1],step=dt,base=d,
                   fraction=meta["fraction"],data=base64.b64encode(normalized.tobytes()).decode(),
                   palette=CMAP(np.linspace(0,1,256),bytes=True).tolist(),actions=meta["actions"],
                   decisions=log)
    (base/"viewer.html").write_text(template.replace("/*DATA*/",json.dumps(payload,separators=(",",":")).replace("<", r"\u003c")))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base",type=Path)
    args = p.parse_args()
    comparison(args.base)
    if (args.base/"raw_wide.npz").exists():
        mesh(args.base)
