from __future__ import annotations

import json
import matplotlib.pyplot as plt
import numpy as np

from analyze_ple import OUT, PLOT, CASES

records = json.loads((OUT/"planar.json").read_text())
arrays = np.load(OUT/"planar_plot_data.npz")
results={}
names=("1541_al0","1541_base","1541_al20")
fig,axs=plt.subplots(2,3,figsize=(12,6.2),layout="constrained",sharex=True,sharey="row")
for c,name in enumerate(names):
    r=records[name]
    g=CASES[name]["geometry"]
    edges=arrays[name+"_edges"]
    ew,vw=map(lambda i:i-1,r["pair"])
    U=[edges[:,1],-np.max(edges[:,2:],axis=1)]
    start_energy=[r["energies_e_eV"][ew],-r["energies_v_eV"][vw]]
    za=g["pitch_nm"]
    zb=za+g["AlGaN_nm"]
    zc=zb+g["WL_nm"]
    z=edges[:,0]
    row={}
    for ax,u,level,carrier in zip(axs[:,c],U,start_energy,("electron","hole")):
        rel=u-level
        peak=arrays[name+"_z"][np.argmax(arrays[name+f"_{'e' if carrier=='electron' else 'h'}_density"])]
        ax.plot(z-zb,rel,color="#275c72",lw=1.3)
        ax.axvspan(za-zb,0,color="#f1d3a8",alpha=.6)
        ax.axvspan(0,zc-zb,color="#99d0bc",alpha=.65)
        ax.axhline(0,color="#617179",lw=.7,ls="--")
        ax.axvline(peak-zb,color="#617179",lw=.7,ls=":")
        routes={}
        for direction,target in (("minus",za-.5),("plus",zc+.5)):
            lo,hi=sorted((peak,target))
            sel=(z>=lo)&(z<=hi)
            index=np.flatnonzero(sel)[np.argmax(rel[sel])]
            ax.scatter(z[index]-zb,rel[index],color="#974b3b",marker="^",zorder=4)
            ax.scatter(target-zb,np.interp(target,z,rel),color="#275c72",marker="s",s=21,zorder=4)
            routes[direction]={"endpoint_nm":float(target),"path_limits_nm":[float(lo),float(hi)],
                               "signed_max_above_WL_state_eV":float(rel[index]),
                               "saddle_nm":float(z[index]),
                               "endpoint_above_WL_state_eV":float(np.interp(target,z,rel))}
        row[carrier]={"state_energy_eV":level,"peak_nm":float(peak),"routes":routes}
        ax.set_title(f"{round(100*g['AlGaN_x']):g}% Al · {carrier}")
        ax.set_xlim(-5.1,3.1)
        ax.grid(axis="y",alpha=.22)
    results[name]=row
for a in axs[:,0]:
    a.set_ylabel("Band edge relative to WL state (eV)")
for a in axs[-1]:
    a.set_xlabel("Growth coordinate from WL base (nm)")
fig.suptitle("1541 planar WL escape · same layer geometry at 15 K")
fig.savefig(PLOT/"06_Al_control_WL_1D_barriers.png",dpi=180)
(OUT/"Al_WL_directional_barriers.json").write_text(json.dumps({
    "method":"1D band-edge maximum minus starting eigenenergy. Start at the maximum of each selected WL probability density. Target the adjacent GaN segment 0.5 nm past the near cap or the insert. All samples retain the nominal insert interval, filled with GaN in the Al-free control. This measures fixed 1D path barriers, no rates.",
    "data":results},indent=2,allow_nan=False)+"\n")

