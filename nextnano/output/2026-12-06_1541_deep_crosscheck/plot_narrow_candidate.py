from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np

from analyze_crosscheck import HERE, PLOTS, SPEC, old


def draw():
    name="1541_xyp45"
    r=next(r for r in json.loads((HERE/"crosscheck.json").read_text())["runs"] if r["case"]==name)
    candidate=r["selected"]["all_5meV_peak_max"]
    g=SPEC["cases"][name]["geometry"]
    q=HERE/name/"bias_00000"/"Quantum"/"active"
    (x,y,z),_,mask,p,_=old.previous.get_state(q/"kp6",candidate["h"],g)
    w=old.previous.weights
    xy=(p*w(z)[:,None,None]).sum(axis=0)
    xz=(p*w(y)[None,:,None]).sum(axis=1)
    fig,(a,b)=plt.subplots(1,2,figsize=(9.4,4.4),layout="constrained")
    m=a.pcolormesh(x,y,xy,shading="auto",cmap="magma")
    a.set(xlabel="Lateral x (nm)",ylabel="Lateral y (nm)",title="A  Hole probability integrated over z",aspect="equal")
    for axis,drawline in ((x,a.axvline),(y,a.axhline)):
        lim=max(abs(axis))-.7
        for side in (-1,1):
            drawline(side*lim,ls="--",color="#9ff1f0",linewidth=.85)
    label=f"{100*candidate['h_boundary_strip']:.1f}% in outer strips"
    a.text(.50,.04,label,ha="center",color="white",transform=a.transAxes,bbox={"facecolor":"black","alpha":.65,"edgecolor":"none"})
    fig.colorbar(m,ax=a,label=r"Probability (nm$^{-2}$)")
    n=b.pcolormesh(x,z,xz,shading="auto",cmap="magma")
    near=g["pitch_nm"]+g["AlGaN_nm"]
    b.axhspan(near,near+g["WL_nm"],color="#abdacc",alpha=.18)
    b.contour(x,z,(mask[:,len(y)//2]==3).astype(float),levels=[.5],colors="white",linewidths=.8)
    b.set(xlabel="Lateral x (nm)",ylabel="Growth z (nm)",title="B  Hole probability integrated over y")
    fig.colorbar(n,ax=b,label=r"Probability (nm$^{-2}$)")
    fig.suptitle("1541 · hole state near the TRPL energy in the narrowest domain")
    fig.savefig(PLOTS/"03_narrow_domain_peak_candidate.png",dpi=175)
    np.savez_compressed(HERE/"narrow_candidate_plot_data.npz",x=x,y=y,z=z,probability_xy=xy,probability_xz=xz)


if __name__=="__main__":
    draw()

