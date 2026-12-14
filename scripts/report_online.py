"""Render the measured timing, controller and forecast comparisons."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
INK, BLUE, GREEN, GRAY, AMBER = "#102e43","#40668a","#007664","#d8e2e7","#a85516"
LABELS = dict(ramp60="Re 60    Ramp",chirp80="Re 80    Chirp",gust100="Re 100  Gusts",
              random120="Re 120  Random",random150="Re 150  New seed",new60="Re 60    Retest",new80="Re 80    Retest")


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def report(base):
    local = read(base/"mac"/"summary.csv")
    local += read(base/"confirmation"/"summary.csv")
    rows = local+read(base/"colab"/"summary.csv")
    fig,axes = plt.subplots(1,3,figsize=(14,6.45),gridspec_kw={"width_ratios":[1.2,1,1]})
    fig.subplots_adjust(left=.156,right=.968,top=.73,bottom=.247,wspace=.23)
    fig.text(.028,.892,"Aperiodic cylinder wakes",color=INK,weight="bold",fontsize=22)
    fig.text(.029,.821,"Full integration  /  training included  /  median of three shuffled rounds per method",
             color=BLUE,fontsize=12)
    y = np.arange(len(rows))[::-1]
    labels = [LABELS[r["case"]] if i<len(local) else "Colab   Re 80" for i,r in enumerate(rows)]
    for i,(ax,title) in enumerate(zip(axes,["Uniform / online time","Grid control  (ms)","Next velocity error  (%)"])):
        ax.set_title(title,pad=15,loc="left",color=INK,weight="bold",fontsize=12)
        ax.set_yticks(y,labels if not i else [])
        ax.tick_params(length=0,pad=9,colors=INK,labelsize=10)
        ax.spines[:].set_visible(False)
        ax.set_ylim(-.5,len(rows)-.5)
        ax.axhspan(-.5,.5,facecolor="#edf4f7",zorder=-2)
        ax.axhspan(.5,2.5,facecolor="#f9f6ee",zorder=-2)
        for j in y:
            ax.axhline(j,c="#e1e8ec",lw=1,zorder=-1)
    a,b,c = axes
    a.axvline(1,c=INK,lw=1,ls="--")
    a.set_xlim(min([.935]+[float(r["paired_min"])-.04 for r in rows if r.get("paired_min")]),
               max([1.35]+[float(r["paired_max"])+.25 for r in rows if r.get("paired_max")]))
    for pos,r in zip(y,rows):
        if r.get("tolerance_ratio"):
            color = GREEN if r["strict"]=="True" else AMBER
            v = float(r["tolerance_ratio"])
            a.plot([float(r["paired_min"]),float(r["paired_max"])],[pos,pos],lw=3,c=color,alpha=.50)
            a.scatter(v,pos,s=55,color=color,zorder=3)
            a.text(float(r["paired_max"])+.023,pos,f"{v:.2f}×",color=color,va="center",fontsize=10)
        else:
            a.text(1.065,pos,"Wake error > 1%",va="center",color=AMBER)
        for ax,old,new,mult in ((b,"old_control_s","control_s",1000),(c,"linear","model",100)):
            x1,x2 = float(r[old])*mult,float(r[new])*mult
            ax.plot([x1,x2],[pos,pos],c=GRAY,lw=3)
            ax.scatter(x1,pos,s=44,color=BLUE,marker="s",zorder=3)
            ax.scatter(x2,pos,s=54,color=GREEN,marker="o",zorder=3)
    for ax in (b,c):
        ax.set_xlim(left=0,right=ax.get_xlim()[1]*1.06)
    for ax,items in ((a,[(GREEN,"o","Strict"),(AMBER,"o","Tolerance only")]),
                     (b,[(BLUE,"s","Phase"),(GREEN,"o","Online")]),
                     (c,[(BLUE,"s","Linear"),(GREEN,"o","Online")])):
        handles = [Line2D([0],[0],ls="",color=color,marker=marker,label=label) for color,marker,label in items]
        ax.legend(handles=handles,loc="upper center",bbox_to_anchor=(.5,-.13),ncol=2,
                  frameon=False,handletextpad=.25,columnspacing=1.2,fontsize=10)
    fig.text(.029,.058,"Strict requires all four errors to match or improve on the baseline. Lines in the first panel span the paired ratios.",
             color=INK,fontsize=10)
    fig.text(.029,.017,"The two retests use new random inlet traces. The blue row repeats the chirp on Colab. All other runs used the same Mac.",
             color=BLUE,fontsize=10)
    fig.savefig(base/"comparison.png",dpi=160)
    plt.close(fig)


def example(base,raw):
    name="chirp80"
    k=149
    with np.load(raw/f"{name}_world.npz") as z:
        state = z["wake"][k,:,:,1]
        mask = z["masks"][k]
    with np.load(raw/f"{name}_predictions.npz") as z:
        pred = z["wake"][k,:,:,1]
    fig,axes = plt.subplots(1,3,figsize=(13.6,3.6))
    fig.subplots_adjust(left=.045,right=.978,top=.78,bottom=.23,wspace=.15)
    fig.text(.039,.896,"Re 80    /    One-step prediction at t* = 131",weight="bold",color=INK,fontsize=16)
    lim = max(abs(pred).max(),abs(state).max())
    for ax,label,x,s in zip(axes,("Forecast v / U","Computed v / U","Forecast error"),
                            (pred,state,pred-state),(lim,lim,abs(pred-state).max())):
        im=ax.imshow(x,origin="lower",extent=[3,10,.6,3.5],vmin=-s,vmax=s,cmap="RdBu_r",
                     interpolation="nearest")
        ax.set_title(label,loc="left",color=INK,fontsize=10)
        ax.set_yticks([1,2,3])
        ax.set_xlabel("x / D",fontsize=9)
        ax.tick_params(labelsize=8,length=2)
        bar=fig.colorbar(im,ax=ax,shrink=.68,pad=.02,fraction=.04)
        bar.ax.tick_params(labelsize=8,length=2)
        bar.outline.set_visible(False)
    axes[0].set_ylabel("y / D",fontsize=9)
    for i,j in zip(*np.where(mask)):
        axes[1].add_patch(plt.Rectangle((3.5+.5*j,.5+.5*i),.5,.5,lw=.65,fc="none",ec="#18364c"))
    axes[1].set(xlim=(3,10),ylim=(.6,3.5))
    fig.text(.04,.056,"Outlined tiles were active before this step. Both velocity fields share a scale. The residual uses its own scale.",
             color=BLUE,fontsize=10)
    fig.savefig(base/"prediction.png",dpi=160)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("base",type=Path,nargs="?",default=ROOT/"benchmarks"/"v5")
    p.add_argument("--arrays",type=Path)
    args=p.parse_args()
    report(args.base)
    if args.arrays:
        example(args.base,args.arrays)
