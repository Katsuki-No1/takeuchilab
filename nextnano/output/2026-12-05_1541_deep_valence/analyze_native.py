from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[2]
IN=REPO/"nextnano"/"input"/HERE.name
PREV=HERE.parent/"2026-12-05_InGaN_PLE_optical_edges"
sys.path.insert(0,str(HERE.parent/"2026-12-03_InGaN_QD_escape_optics"))
import analyze as previous

SPEC=json.loads((IN/"variants.json").read_text(encoding="utf-8"))
REFERENCE=json.loads((PREV/"PL_comparison.json").read_text(encoding="utf-8"))["data"]["15"]["peak_eV"]
CUTOFFS=(.005,.010,.025)
PLOTS=HERE/"visualize"
BLUE="#356b8c"
RED="#a44743"
TEAL="#3a8b75"


def verify_materials(name,mats):
    import re
    db=(HERE/name/"simulation_database.txt").read_text()
    parts=re.split(r"\bbinary_wz\s*\{",db)
    verified={}
    for material,values in mats.items():
        text=[p for p in parts if re.search(rf'\bname\s*=\s*"{re.escape(material)}"',p)][-1]
        entries={"bandgap":values["Eg_0K"],"bandoffset":values["bandoffset"],"p1":values["Psp"],
                 "e31":values["e31"],"e33":values["e33"],"e15":values["e15"],
                 "mass_l":values["me_parallel"],"mass_t":values["me_perpendicular"]}
        for key in ("mass_l","mass_t"):
            pattern=r'\bGamma\s*\{[^}]*?\b'+key+r'\s*=\s*([\d.eE+-]+)'
            actual=float(re.search(pattern,text,re.S)[1])
            np.testing.assert_allclose(actual,entries.pop(key),atol=1e-8)
        for key,value in entries.items():
            pattern=rf"\b{key}\s*=\s*([\d.eE+-]+)"
            actual=float(re.search(pattern,text)[1])
            np.testing.assert_allclose(actual,value,atol=1e-8)
        verified[material]=True
    return verified


def catalogue(name):
    case=SPEC["native_deep"] if name=="1541_deep320" else SPEC["cases"][name]
    g,mats=case["geometry"],case["materials"]
    q=HERE/name/"bias_00000"/"Quantum"/"active"
    ec=previous.table(q/"Gamma"/"energy_spectrum_k00000.dat")
    val=previous.table(q/"kp6"/"energy_spectrum_k00000.dat")
    ga,va=q/"Gamma",q/"kp6"
    axes,w,mask,_,_=previous.get_state(ga,int(ec[0,0]),g)
    x,y,z=axes
    radius=x[None,None,:]**2+y[None,:,None]**2
    is_under_dot=(mask==2)&(radius<=(g["D_nm"]/2)**2)
    is_near=(mask==3)|is_under_dot
    _,coeff=previous.p_coefficients(g)
    e_states=[]
    e_psi=[]
    for i,energy in ec:
        _,_,_,pdf,rec=previous.get_state(ga,int(i),g)
        _,f=previous.amplitude(ga,int(i))
        e_psi.append(f.ravel())
        e_states.append({"eV":float(energy),"average_z_nm":float((pdf*w*z[:,None,None]).sum()),**rec})
    ef=np.array(e_psi)
    # Independent Bloch and overlap calculations are circularly symmetric only
    # for ideal geometry; store both in-plane components before averaging.
    left=[ef.conj()*(w*coeff[mask,int(k!="z")]).ravel() for k in "xyz"]
    pairs=[]
    hole_states=[]
    for idx,(j,vE) in enumerate(val):
        j=int(j)
        _,_,_,hprob,p=previous.get_state(va,j,g)
        data={"eV":float(vE),"near_QD_prob":float((w*hprob)[is_near].sum()),
              "average_z_nm":float((hprob*w*z[:,None,None]).sum()),**p}
        hole_states.append(data)
        m=np.zeros((3,len(ec)))
        raw_prob=np.zeros(hprob.shape)
        for k,label in enumerate("xyz"):
            for spin in (1,2):
                _,f=previous.amplitude(va,j,f"{label}{spin}")
                raw_prob+=abs(f)**2
                m[k]+=abs(left[k]@f.ravel())**2
        if np.max(abs(raw_prob-hprob))>1e-7:
            raise ValueError(f"State {j}: spinor magnitude does not reproduce the saved probability")
        for i,e in enumerate(e_states):
            E=e["eV"]-vE
            pairs.append({"e":e["index"],"h":j,"E_eV":float(E),"delta_from_TRPL_eV":float(E-REFERENCE),
                          "mx2":float(m[0,i]),"my2":float(m[1,i]),"mz2":float(m[2,i]),
                          "inplane_M2":float(np.mean(m[:2,i]))})
    for e in e_states:
        for result in [r for r in pairs if r["e"]==e["index"]]:
            result["e_above_ground_eV"]=float(e["eV"]-e_states[0]["eV"])
            result["h_above_hole_ground_eV"]=float(hole_states[0]["eV"]-hole_states[result["h"]-1]["eV"])
    rank={}
    for win in CUTOFFS:
        close=[r for r in pairs if abs(r["delta_from_TRPL_eV"])<=win]
        rank[f"{win*1000:g}meV"]={
            "total":len(close),
            "brightest_inplane":max(close,key=lambda r:r["inplane_M2"],default=None),
            "brightest_inplane_e1":max([r for r in close if r["e"]==1],key=lambda r:r["inplane_M2"],default=None),
            "brightest_c":max(close,key=lambda r:r["mz2"],default=None)}
    if (q/"Gamma_kp6"/"transition_energies_k00000.txt").exists():
        ref=previous.table(q/"Gamma_kp6"/"transition_energies_k00000.txt")
        np.testing.assert_allclose(ref[:,2],ec[ref[:,0].astype(int)-1,1]-val[ref[:,1].astype(int)-1,1],atol=1e-6,rtol=6e-6)
    input_hash=hashlib.sha256((HERE/name/(name+".nnp")).read_bytes()).hexdigest()
    assert input_hash==(case["input_sha256"] if name=="1541_deep320" else case["sha256"])
    parent_check={}
    if name=="1541_deep320":
        q0=HERE.parent/"2026-12-05_InGaN_PLE_optical_edges"/"1541_QD_48"/"bias_00000"/"Quantum"/"active"
        ec0=previous.table(q0/"Gamma"/"energy_spectrum_k00000.dat")[:,1]
        v0=previous.table(q0/"kp6"/"energy_spectrum_k00000.dat")[:,1]
        parent_check={"electron_max_abs_eV":float(np.max(abs(ec0-ec[:,1]))),
                      "valence_first_48_max_abs_eV":float(np.max(abs(v0-val[:len(v0),1])))}
    out={"case":name,"parent_spectrum_comparison":parent_check,"TRPL_max_eV":REFERENCE,"input_checksum":input_hash,"material_checks":verify_materials(name,mats),
         "states_e":e_states,"states_h":hole_states,"pairs":pairs,"near_TRPL":rank,
         "strongest":max(pairs,key=lambda r:r["inplane_M2"]),
         "baseline_pair":pairs[0],
         "analysis":"Same-case e and valence energies, k=0, without a rigid shift, excitonic energy shift, occupations, line broadening or fit. Matrix element is spin summed local Kane interband envelope integral as in the parent analysis. Energy windows 5, 10 and 25 meV are display/comparison windows, not experimental uncertainties. Log plots display values below 1e-25 at 1e-25; the JSON stores original values."}
    (HERE/f"{name}_native.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    print(name,"valence range",val[0,1],val[-1,1],"pair",pairs[0],"strongest bands near PL",rank,flush=True)
    return out


def plot_deep(r):
    states,pairs=r["states_h"],r["pairs"]
    fig,(a,b)=plt.subplots(1,2,figsize=(11,4.7),layout="constrained")
    for key,color,label in (("weight_QD",RED,"Inside QD"),("weight_WL",TEAL,"Inside WL"),("near_QD_prob",BLUE,"QD + WL beneath it")):
        a.scatter([x["eV"] for x in states],[100*x[key] for x in states],s=10,color=color,label=label)
    e0=r["states_e"][0]["eV"]
    a.axvline(e0-REFERENCE,color="#333",ls="--",label="Trial target with electron ground state")
    a.set(xlabel="Valence electron energy (eV)",ylabel="Integrated hole probability (%)",title="A  Hole localization")
    a.legend(fontsize=8)
    for use,label,color in (([p for p in pairs if p["e"]>1],"Other electron states",BLUE),
                            ([p for p in pairs if p["e"]==1],"Electron ground state",RED)):
        b.scatter([p["E_eV"] for p in use],[max(1e-25,p["inplane_M2"]) for p in use],s=10,color=color,alpha=.7,label=label)
    b.axvspan(REFERENCE-.01,REFERENCE+.01,color="#ebd3d2",alpha=.7)
    b.axvline(REFERENCE,color="#813b40",ls="--",label="Measured TRPL maximum")
    b.set(xlabel="Photon energy (eV)",ylabel="In-plane |M|² (eV² nm²)",yscale="log",title="B  Optical transitions")
    b.legend(fontsize=8)
    for ax in (a,b):
        ax.grid(alpha=.2)
    fig.suptitle(f"1541 at 15 K · {len(states)} native 6-band valence states")
    fig.savefig(PLOTS/"01_native_valence_spectrum.png",dpi=175)


def plot_best_states(r):
    case=SPEC["native_deep"] if r["case"]=="1541_deep320" else SPEC["cases"][r["case"]]
    g=case["geometry"]
    q=HERE/r["case"]/"bias_00000"/"Quantum"/"active"
    close=r["near_TRPL"]["5meV"] if r["case"]=="1541_shape_low" else r["near_TRPL"]["10meV"]
    candidates=[("Electron ground state",q/"Gamma",1),
                ("Hole ground state",q/"kp6",r["states_h"][0]["index"])]
    for title,choice in (("Strongest near experimental energy",close["brightest_inplane"]),
                         ("Strongest near target with ground electron",close["brightest_inplane_e1"])):
        if choice:
            candidates.append((title+f"\nHole {choice['h']} · {choice['E_eV']:.3f} eV",q/"kp6",choice["h"]))
    if r["case"]=="1541_shape_low" and close["brightest_inplane"]:
        e=close["brightest_inplane"]["e"]
        candidates.append((f"Excited electron {e} of selected pair",q/"Gamma",e))
    fig,axs=plt.subplots(2,2,figsize=(11,7.3),layout="constrained",sharex=True,sharey=True)
    data={}
    for i,(ax,(label,src,idx)) in enumerate(zip(axs.flat,candidates)):
        (x,y,z),w,mask,ph,record=previous.get_state(src,idx,g)
        p=(previous.weights(y)[None,:,None]*ph).sum(axis=1)
        j=np.argmin(abs(y))
        b=g["pitch_nm"]+g["AlGaN_nm"]
        mesh=ax.pcolormesh(x,z,p,shading="auto",cmap="magma")
        ax.contour(x,z,(mask[:,j,:]==3).astype(float),levels=[.5],colors="white",linewidths=.8)
        ax.axhspan(b,b+g["WL_nm"],color="#a0e2cf",alpha=.15)
        ax.set(title=label,xlabel="Lateral x (nm)",ylabel="Growth z (nm)")
        fig.colorbar(mesh,ax=ax,label="Probability density integrated over y (nm⁻²)")
        data.update({f"{i}_{k}":v for k,v in dict(x=x,z=z,p=p,qd=mask[:,j,:]==3).items()})
    for ax in list(axs.flat)[len(candidates):]:
        ax.axis("off")
    fig.suptitle("1541 3D wavefunctions at 15 K" + (" · smaller measured QD" if r["case"]=="1541_shape_low" else ""))
    fname="04_smaller_QD_wavefunctions" if r["case"]=="1541_shape_low" else "02_candidate_wavefunctions"
    fig.savefig(PLOTS/f"{fname}.png",dpi=165)
    np.savez_compressed(HERE/f"{fname}_data.npz",**data)


if __name__=="__main__":
    PLOTS.mkdir(exist_ok=True)
    for name in sys.argv[1:]:
        data=catalogue(name)
        if name=="1541_deep320":
            plot_deep(data)
            plot_best_states(data)

