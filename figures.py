"""Plot map and uncertainty comparisons after running tomography.py."""
import json
from pathlib import Path
import csv

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path("results")
NAVY, TEAL, RED, BLUE, GREY = "#16334a", "#007769", "#c54a2b", "#3968ac", "#5a7282"
plt.rcParams.update({
    "font.size": 10, "axes.labelcolor": NAVY, "text.color": NAVY,
    "xtick.color": GREY, "ytick.color": GREY, "axes.edgecolor": "#a9b9c3",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlesize": 11,
    "legend.frameon": False, "axes.axisbelow": True, "grid.color": "#e0e9ed",
    "legend.fontsize": 9, "savefig.dpi": 180, "pdf.fonttype": 42,
})


def save(fig, name):
    fig.savefig(OUT / (name + ".png"), bbox_inches="tight", pad_inches=.12)
    plt.close(fig)


def main():
    maps = json.loads((OUT/"maps.json").read_text())
    with (OUT/"metrics.csv").open() as f:
        rows = {r["design"]: r for r in csv.DictReader(f)}
    names = ["narrow", "one_view", "two_views"]
    labels = ["Half aperture","Full aperture","Orthogonal views"]
    fig,ax = plt.subplots(2, 4, figsize=(10.5, 5.85), layout="constrained")
    truth = np.array(maps["truth"])
    for j,key in enumerate(["truth"]+names):
        if j==0:
            a = truth
            b = np.full_like(a,10.)
            lab = "True speed"
            lab2 = "Prior SD"
        else:
            a = np.array(maps[key]["speed"])
            b = np.array(maps[key]["sd"])
            lab = labels[j-1]
            lab2 = f"Mean SD  {float(rows[key]['sd_slowness']):.2f}"
        for i,(m,cm,limits,title) in enumerate([(a,"RdBu_r",(1480,1600),lab),
                                                (b,"viridis",(3,10),lab2)]):
            im=ax[i,j].imshow(m,cmap=cm,vmin=limits[0],vmax=limits[1],
                              interpolation="nearest",extent=(0,32,32,0))
            ax[i,j].set_title(title, fontsize=11, pad=8)
            ax[i,j].set_xticks([0,16,32])
            ax[i,j].set_yticks([0,16,32])
            if not j:
                ax[i,j].set_ylabel("Depth (mm)")
            if i:
                ax[i,j].set_xlabel("Lateral (mm)")
            if j==3:
                cb=fig.colorbar(im,ax=ax[i,:],shrink=.8,aspect=15,pad=.02)
                cb.set_label(["Speed (m/s)", "Slowness SD (µs/m)"][i])
    save(fig,"tomography_maps")
    fig,ax = plt.subplots(1,2,figsize=(10,4.35),layout="constrained")
    keys = ["narrow","sparse","few_tx","few_rx","one_view","dense","two_views"]
    labels = ["Half aperture · 256","8 × 8 · 64","8 × 32 · 256","32 × 8 · 256",
              "16 × 16 · 256","32 × 32 · 1,024","2 × (8 × 16) · 256"]
    y = np.arange(len(keys))
    for i,k in enumerate(keys):
        r=rows[k]
        color=TEAL if k=="two_views" else BLUE if k=="one_view" else GREY
        val=float(r["matched_rmse"])
        ax[0].barh(i,val,color=color,height=.57)
        ax[0].text(val+.25,i,f"{val:.2f}",fontsize=9,va="center")
        lat,depth=[float(r[v+"_sd_ratio"]) for v in ("lateral","depth")]
        ax[1].plot([lat,depth],[i,i],color="#b1c8cc",lw=2)
        ax[1].scatter(lat,i,s=65,color=TEAL,marker="o",label="Left – right" if i==0 else None)
        ax[1].scatter(depth,i,s=35,color=RED,marker="D",edgecolor="white",linewidth=.7,
                      label="Top – bottom" if i==0 else None)
    ax[0].set_title("A    Mean error across 256 fields",pad=12)
    ax[0].set_xlabel("Map RMSE (m/s)")
    ax[0].set_xlim(0,23.5)
    ax[0].set_yticks(y,labels)
    ax[1].set_yticks(y,[""]*len(y))
    ax[1].set_title("B    Uncertainty in half-field contrasts",pad=12)
    ax[1].set_xlabel("Posterior SD / prior SD")
    ax[1].set_xlim(-.04,1.04)
    ax[1].legend(loc="lower center",ncol=2,fontsize=9)
    for a in ax:
        a.set_ylim(7.5,-.65)
        a.grid(axis="x")
    save(fig,"tomography_geometry")


if __name__ == "__main__":
    main()
