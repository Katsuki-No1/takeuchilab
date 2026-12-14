from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.sparse.linalg import eigsh

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[2]
PREVIOUS=HERE.parent/"2026-12-05_InGaN_PLE_optical_edges"
sys.path.insert(0,str(HERE.parent/"2026-12-03_InGaN_QD_escape_optics"))
from analyze import device, table, amplitude
from targeted_hh import hamiltonian

PL=json.loads((PREVIOUS/"PL_comparison.json").read_text())["data"]["15"]["peak_eV"]
INPUT=REPO/"nextnano"/"input"/HERE.name


def get_case(name):
    if name=="baseline":
        case=json.loads((INPUT/"parent_parameters.json").read_text())["cases"]["1541_QD_48"]
        return PREVIOUS/"1541_QD_48",case["geometry"],case["actual_material_values"]
    case=json.loads((INPUT/"variants.json").read_text())["cases"][name]
    return HERE/name,case["geometry"],case["materials"]


def screen(name, g, mats, folder):
    axes,names,_,ev=device(folder)
    x,y,z=axes
    box=g["central_quantum_box_nm"]
    coordinates=tuple(axis[(axis>=box[label][0])&(axis<=box[label][1])] for axis,label in zip(axes,"xyz"))
    ix,iy,iz=[(axis>=box[label][0])&(axis<=box[label][1]) for axis,label in zip(axes,"xyz")]
    selected=iz[:,None,None]&iy[None,:,None]&ix[None,None,:]
    def width(axis):
        delta=np.diff(axis)
        return np.diff(np.r_[axis[0]-delta[0]/2,(axis[1:]+axis[:-1])/2,axis[-1]+delta[-1]/2])
    widths=tuple(width(axis) for axis in axes)
    w=widths[2][:,None,None]*widths[1][None,:,None]*widths[0][None,None,:]
    masses={key:(-1/(v["A1"]+v["A3"]),-1/(v["A2"]+v["A4"])) for key,v in mats.items()}
    h=hamiltonian(-ev,names,widths,selected,masses)
    local_names=names[selected]
    qd=local_names=="QD_In25"
    wl=local_names=="WL_In20"
    gx,gy,gz=coordinates
    zz,yy,xx=np.meshgrid(gz,gy,gx,indexing="ij")
    coords=np.stack((zz,yy,xx),axis=-1)
    under=(xx.ravel()**2+yy.ravel()**2<=(g["D_nm"]/2)**2)&wl
    q=folder/"bias_00000"/"Quantum"/"active"/"Gamma"
    estate=table(q/"energy_spectrum_k00000.dat")
    erow=[]
    for i,v in estate:
        ax,psi=amplitude(q,int(i))
        ef=RegularGridInterpolator(ax[::-1],psi,bounds_error=False,fill_value=0)(coords).ravel()
        ef=ef*np.sqrt(w[selected])
        erow.append((int(i),v,ef/np.linalg.norm(ef)))
    centers=np.sort(np.unique(np.round([en-PL-.010 for _,en,_ in erow],3)))
    all_results=[]
    for center in centers:
        # Group both close energies and their actual probability/overlap properties in the output.
        val,vec=eigsh(h,k=16,sigma=-center,which="LM",tol=3e-9)
        errors=np.linalg.norm(h@vec-vec*val[None,:],axis=0)
        if errors.max()>1e-6:
            raise ValueError(f"Residual {errors.max()} near {center}")
        print(name,center,"range",(-val.max(),-val.min()),"max QD",float((abs(vec[qd,:])**2).sum(axis=0).max()),flush=True)
        for column,(value,error) in enumerate(zip(val,errors)):
            f=vec[:,column]
            prob=f*f
            p_qd=float(prob[qd].sum())
            p_wl=float(prob[wl].sum())
            qp=float(prob[qd|under].sum())
            for ei,en,ef in erow:
                energy=float(en+value)
                ov=float(abs(ef.conj()@f)**2)
                current=dict(target_center_eV=float(center),electron=int(ei),valence_energy_eV=float(-value),
                             transition_eV=energy,offset_eV=energy-PL,scalar_envelope_overlap_sq=ov,
                             hole_QD_fraction=p_qd,hole_WL_fraction=p_wl,hole_QD_plus_footprint_WL_fraction=qp,
                             hole_z_centre_nm=float(np.dot(coords[...,0].ravel(),prob)),
                             residual=float(error))
                all_results.append(current)
    out={"case":name,"source":str(folder.relative_to(REPO)),"geometry":g,
         "numerical_box_nm":box,"mass_source":"c and basal axis HH approximations from material A1+A3 and A2+A4",
         "TRPL_max_eV":PL,"same_reference_eigenvalues_eV":estate.tolist(),
         "method":"Read saved nextnano 3D cell-centred average valence edges and material indices. Scalar connected 3D HH envelope Hamiltonian from prior activity, diagonalizing near sampled targets with shift-invert, 16 states per target. Max of three valence edges, finite-volume cells, hard outer box, no separate wall at QD or WL. Interpolate nextnano electron amplitude trilinearly to cell centres, renormalize it and compute scalar envelope overlap, without valence mixing or optical selection rules. Display same-state repeated hits because search windows overlap. No alignment, smoothing, clipping, broadening or fit.",
         "results":all_results}
    (HERE/f"{name}_scalar_screen.json").write_text(json.dumps(out,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8")
    PLOT=HERE/"visualize"
    PLOT.mkdir(exist_ok=True)
    fig,axs=plt.subplots(1,2,figsize=(11,4.6),layout="constrained")
    q1=[v for v in all_results if v["electron"]==1]
    for quota,label,color in (("hole_QD_fraction","QD","#9d4640"),("hole_WL_fraction","WL","#249487"),
                              ("hole_QD_plus_footprint_WL_fraction","QD + underlying WL","#526b8d")):
        axs[0].scatter([r["valence_energy_eV"] for r in q1],[r[quota]*100 for r in q1],c=color,s=12,label=label)
    axs[0].axvline(float(estate[0,1]-PL),color="#333",ls="--",label="Target for electron ground state")
    axs[0].set(xlabel="Scalar valence energy (eV)",ylabel="Probability in region (%)",title="A  Hole location")
    axs[0].legend(fontsize=8)
    m=axs[1].scatter([r["transition_eV"] for r in all_results],
                   [r["scalar_envelope_overlap_sq"] for r in all_results],
                   c=[100*r["hole_QD_fraction"] for r in all_results],s=12,cmap="viridis")
    axs[1].axvline(PL,color="#833840",ls="--",label="1541 TRPL maximum")
    axs[1].set(yscale="log",ylabel="Scalar envelope overlap squared",xlabel="Transition energy (eV)",title="B  Targeted scalar screening")
    axs[1].legend(fontsize=8)
    fig.colorbar(m,ax=axs[1],label="Hole probability in QD (%)")
    fig.suptitle(f"1541 at 15 K · {name} · screening on nextnano field")
    fig.savefig(PLOT/f"{name}_scalar_screen.png",dpi=165)
    print(name,"strongest close",max((r for r in all_results if abs(r["offset_eV"])<.015),
                                      key=lambda r:r["scalar_envelope_overlap_sq"],default=None),flush=True)


if __name__=="__main__":
    for name in sys.argv[1:]:
        folder,g,mats=get_case(name)
        screen(name,g,mats,folder)

