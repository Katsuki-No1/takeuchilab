from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import eigh_tridiagonal

from analyze import OUT, SPEC, SAMPLES, device

KINETIC = 0.0380998212
MARGINS = (2.5, 3.5)


def solve(z, edge, mass, wl):
    dz=np.diff(z)
    faces=np.r_[z[0]-dz[0]/2,(z[:-1]+z[1:])/2,z[-1]+dz[-1]/2]
    w=np.diff(faces)
    link=KINETIC/(dz*(mass[:-1]+mass[1:])*0.5)
    diag=edge.copy()
    diag[:-1]+=link/w[:-1]
    diag[1:]+=link/w[1:]
    diag[0]+=2*KINETIC/(mass[0]*w[0]**2)
    diag[-1]+=2*KINETIC/(mass[-1]*w[-1]**2)
    eig,psi=eigh_tridiagonal(diag,-link/np.sqrt(w[1:]*w[:-1]))
    frac=(psi[wl,:]**2).sum(axis=0)
    idx=next((i for i,p in enumerate(frac) if p>=0.5),None)
    return eig,frac,idx,w,psi


def main():
    p=OUT/"analysis.json"
    data=json.loads(p.read_text(encoding="utf-8"))
    summary={}
    fig,axes=plt.subplots(1,3,figsize=(12,3.7),layout="constrained",sharey=False)
    for sample,ax in zip(SAMPLES,axes):
        r=data["samples"][sample]
        path=r["electron_escape"]["wl"]
        _k,j,i=path["path_grid_zyx"][-1]
        g=SPEC["geometry"][sample]
        axes_base,nm,ec,_=device(OUT/(sample+"_valence24"))
        x,y,z=axes_base
        name=nm[:,j,i]
        b=g["pitch_nm"]+g["AlGaN_nm"]
        cap=b+g["WL_nm"]
        masses={key:value["me_parallel"] for key,value in SPEC["materials"].items()}
        e_qd=r["electron"]["energy_eV"]
        records=[]
        for margin in MARGINS:
            include=(z>=b-margin)&(z<=cap+margin)
            region=name[include]=="WL_In20"
            zi=z[include]
            edge=ec[include,j,i]
            eig,frac,index,width,psi=solve(zi,edge,np.asarray([masses[key] for key in name[include]]),region)
            e=None if index is None else float(eig[index])
            records.append({"margin_nm":margin,"z_nm":zi.tolist(),"Ec_eV":edge.tolist(),
                            "materials":name[include].tolist(),"energies_eV":eig.tolist(),
                            "WL_weights":frac.tolist(),"selected_index":index,
                            "first_WL_majority_energy_eV":e,
                            "WL_level_minus_QD_e_eV":None if e is None else e-e_qd,
                            "path_or_receiving_level_eV":None if e is None else max(e-e_qd,path["barrier_eV"]),
                            "selected_probability_per_nm":None if index is None else (psi[:,index]**2/width).tolist()})
        row=records[-1]
        ax.plot(row["z_nm"],row["Ec_eV"],color="#2d6b9a",label="$E_c$")
        ax.axvspan(b,cap,color="#ceebe7",label="WL")
        ax.axhline(e_qd,color="#a34d35",ls=":",label="QD electron")
        level=row["first_WL_majority_energy_eV"]
        if level is not None:
            for entry,style in zip(records,("--","-.")):
                ax.axhline(entry["first_WL_majority_energy_eV"],color="#397950",ls=style,
                           label=f"WL level ({entry['margin_nm']:.1f} nm margin)")
        ax.set(title=sample,xlabel="Growth axis (nm)",ylabel="Energy (eV)")
        ax.grid(alpha=.18)
        ax.legend(fontsize=7)
        summary[sample]={"line_xy_nm":[float(x[i]),float(y[j])],"source_QD_e_eV":e_qd,
                         "band_path_barrier_over_Ee_eV":path["barrier_eV"],"tests":records}
        print(sample,[(row["first_WL_majority_energy_eV"],row["WL_level_minus_QD_e_eV"],
                       row["path_or_receiving_level_eV"]) for row in records])
    fig.suptitle("Local WL electron receiving level on the same 3D band-edge reference")
    fig.savefig(OUT/"visualize"/"wl_electron_receiving_level.png",dpi=160)
    (OUT/"wl_electron_receiving_level.json").write_text(json.dumps({
        "method":"Extract vertical Ec at the ending lateral coordinates of the QD-to-WL path. Estimate local z-quantization with 1D symmetric finite volumes and interpolated c-axis electron masses using the same potential. Dirichlet walls with margins 2.5 and 3.5 nm on both sides of central WL. Use lowest eigenstate with at least 50% probability within the WL cells. No smoothing, shifting, fitting, tunneling, occupations, or phonon rates. Report level spacing independently from the geometrical band saddle; their maximum is a joint threshold proxy.",
        "samples":summary
    },indent=2,allow_nan=False)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()

