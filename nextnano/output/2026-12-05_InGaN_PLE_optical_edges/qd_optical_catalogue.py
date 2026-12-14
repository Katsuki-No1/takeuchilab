from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from analyze_ple import CASES, OUT, REPO, PLOT, old
from compare_ple import PL

def main():
    qd=json.loads((OUT/"qd.json").read_text())
    src=REPO/qd["source"]
    folder=src/"bias_00000"/"Quantum"/"active"
    g=CASES["1541_QD_48"]["geometry"]
    v=qd["all_valence"]
    e=old.table(folder/"Gamma"/"energy_spectrum_k00000.dat")
    axes,w,mask,_,_=old.get_state(folder/"Gamma",int(e[0,0]),g)
    _,coeff=old.p_coefficients(g)
    ef=np.array([old.amplitude(folder/"Gamma",int(state))[1].ravel() for state,E in e])
    e_char=[old.get_state(folder/"Gamma",int(state),g)[4] for state,E in e]
    m=np.zeros((3,len(v),len(e)))
    for axis,label in enumerate("xyz"):
        left=ef.conj()*(w*coeff[mask,int(label!="z")]).ravel()
        for j,r in enumerate(v):
            for spin in (1,2):
                _,f=old.amplitude(folder/"kp6",r["index"],f"{label}{spin}")
                m[axis,j]+=abs(left@f.ravel())**2
    te=(m[0]+m[1])/2
    energies=e[None,:,1]-np.array([x["energy_eV"] for x in v])[:,None]
    peak=PL["data"]["15"]["maximum_energy_eV"]
    win=(min(PL["data"]["15"]["photon_energy_eV"]),max(PL["data"]["15"]["photon_energy_eV"]))
    rec=[]
    for j,h in enumerate(v):
        for i,(e_id,e_energy) in enumerate(e):
            rec.append({"electron":int(e_id),"valence":h["index"],"eV":float(energies[j,i]),
                        "TE_eV2nm2":float(te[j,i]),"c_axis_eV2nm2":float(m[2,j,i]),
                        "electron_QD_weight":e_char[i]["weight_QD"],
                        "hole_QD_weight":h["weight_QD"],"hole_near_QD_weight":h["QD_and_underlying_WL_weight"],
                        "delta_from_PL_max_eV":float(energies[j,i]-peak)})
    visible=[r for r in rec if win[0]<r["eV"]<win[1]]
    bright=sorted(visible,key=lambda r:r["TE_eV2nm2"],reverse=True)[:8]
    closest=sorted(visible,key=lambda r:abs(r["delta_from_PL_max_eV"]))[:8]
    (OUT/"QD_transition_catalogue.json").write_text(json.dumps({"source":qd["source"],"note":
        "Only transitions among the finite set of solved states; dipole at k=0; no broadening, occupation, capture weights or Coulomb shifts.",
        "PL_max_eV":peak,"PL_spectral_window_eV":win,"strongest_in_window":bright,"nearest_in_energy":closest,"all":rec},
        indent=2,allow_nan=False)+"\n")
    fig,axs=plt.subplots(2,1,figsize=(10,6.3),layout="constrained",sharex=True)
    pl=PL["data"]["15"]
    axs[0].plot(pl["photon_energy_eV"],np.array(pl["integrated_counts_per_original_bin"])/1000,color="#344955")
    axs[0].set(ylabel="$10^3$ counts per bin",title="A  Measured 15 K TRPL spectrum, integrated after maximum")
    hq=np.broadcast_to(np.array([r["weight_QD"] for r in v])[:,None],te.shape)
    marker=axs[1].scatter(energies.ravel(),np.maximum(te.ravel(),1e-20),c=hq.ravel()*100,s=15,cmap="viridis")
    axs[1].set(yscale="log",ylabel="In-plane $|M|^2$ (eV$^2$ nm$^2$)",xlabel="Photon energy (eV)",
               title="B  QD-region computed transitions · without Coulomb correction")
    fig.colorbar(marker,ax=axs[1],label="Hole probability in QD (%)")
    for a in axs:
        a.set_xlim(min(win[0],energies.min())-.016, max(win[1], energies.max())+.02)
        a.axvline(peak,ls="--",color="#96505b",lw=1)
        a.grid(alpha=.2)
    fig.suptitle("1541 · comparison of 3D single-particle transitions and PL")
    fig.savefig(PLOT/"07_QD_optical_line_catalogue.png",dpi=180)
    print("BRIGHT",bright[:3])
    print("CLOSEST",closest[:3])


if __name__=="__main__":
    main()

