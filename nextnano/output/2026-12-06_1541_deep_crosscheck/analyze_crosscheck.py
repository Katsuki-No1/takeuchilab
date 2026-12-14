from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
import numpy as np

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[2]
PARENT=HERE.parent/"2026-12-05_1541_deep_valence"
FULL=HERE.parent/"2026-12-05_InGaN_PLE_optical_edges"
IN=REPO/"nextnano"/"input"/HERE.name
SPEC=json.loads((IN/"variants.json").read_text())
PLOTS=HERE/"visualize"
sys.path.insert(0,str(PARENT))
import analyze_native as old

# Reuse the prior 3D wavefunction integration, native transition comparison and DB validation.
old.HERE=HERE
old.SPEC=SPEC
old.PLOTS=PLOTS
sys.path.insert(0,str(FULL))
from compare_ple import frozen_coulomb

TARGET=old.REFERENCE
COLORS=["#a64e47","#286f83","#6a5a86"]
ORIGINAL=FULL/"1541_QD_48"
WINDOWS=(.010,.025,.050)


def state_quantities(q, case, i, j):
    g=case["geometry"]
    axes,w,mask,pe,er=old.previous.get_state(q/"Gamma",i,g)
    _,_,_,ph,hr=old.previous.get_state(q/"kp6",j,g)
    x,y,z=axes
    loc=(abs(x[None,None,:])<=6)&(abs(y[None,:,None])<=6)
    qd_foot=(mask==3)|((mask==2)&(x[None,None,:]**2+y[None,:,None]**2<=(g["D_nm"]/2)**2))
    rim=(abs(x[None,None,:])>=max(abs(x))-.7)|(abs(y[None,:,None])>=max(abs(y))-.7)
    local={"e_core":float(np.sum(w*pe*loc)),"h_core":float(np.sum(w*ph*loc)),
           "h_boundary_strip":float(np.sum(w*ph*rim)),
           "h_QD_and_underlying_WL":float((w*ph)[qd_foot].sum())}
    eps=case["materials"]["WL_In20"]
    dielectric=(eps["epsilon_parallel"]*eps["epsilon_perpendicular"]**2)**(1/3)
    coul=[frozen_coulomb(axes,pe,ph,dielectric,step) for step in (.30,.22)]
    return local,coul


def compare_field(active, reference):
    axes, fields=old.previous.field(active)
    ref_axes, ref_fields=old.previous.field(reference)
    for x,y in zip(axes,ref_axes):
        np.testing.assert_array_equal(x,y)
    return max(float(np.max(abs(x-y))) for x,y in zip(fields,ref_fields))


def reduce_case(name):
    location=HERE/f"{name}_native.json"
    r=json.loads(location.read_text()) if location.exists() else old.catalogue(name)
    parent=ORIGINAL/"bias_00000"
    d=HERE/name/"bias_00000"
    q=d/"Quantum"/"active"
    case=SPEC["cases"][name]
    # Both electrostatic solutions are recomputed from the same strain, structure and device mesh.
    max_phi=compare_field(d/"potential.fld",parent/"potential.fld")
    max_edge=compare_field(d/"bandedges.fld",parent/"bandedges.fld")
    e_ground_full=old.previous.table(parent/"Quantum"/"active"/"Gamma"/"energy_spectrum_k00000.dat")[0,1]
    v_ground_full=old.previous.table(parent/"Quantum"/"active"/"kp6"/"energy_spectrum_k00000.dat")[0,1]
    poss=r["pairs"]
    by_h=r["states_h"]
    close={}
    roles={"all_5meV_peak_max":r["near_TRPL"]["5meV"]["brightest_inplane"]}
    for w in WINDOWS:
        cand=[row for row in poss if abs(row["delta_from_TRPL_eV"])<=w]
        eg=[row for row in cand if row["e"]==1]
        key=f"{w*1000:g}meV"
        close[key]={"tested_pairs":len(cand),"e1_pairs":len(eg),
                    "sum_M2_inplane_e1":float(sum(u["inplane_M2"] for u in eg)),
                    "max_M2_inplane_e1":max(eg,key=lambda v:v["inplane_M2"],default=None)}
        if w==.025:
            roles["e1_peak_max"]=close[key]["max_M2_inplane_e1"]
            roles["all_peak_max"]=max(cand,key=lambda v:v["inplane_M2"],default=None)
    above=[row for row in poss if row["e"]==1 and .010<=row["delta_from_TRPL_eV"]<=.040]
    roles["e1_for_coulomb_shift"]=max(above,key=lambda v:v["inplane_M2"],default=None)
    hb=sorted(r["states_h"],key=lambda v:v["weight_QD"],reverse=True)
    roles["e1_largest_QD_hole"]=next((u for u in poss if u["e"]==1 and u["h"]==hb[0]["index"]),None)
    result={}
    cache={}
    for role,row in roles.items():
        if not row:
            continue
        i,j=row["e"],row["h"]
        if (i,j) not in cache:
            cache[i,j]=state_quantities(q,case,i,j)
        locality,correction=cache[i,j]
        h=by_h[j-1]
        result[role]={**row,**locality,"h_eV":h["eV"],"h_QD_fraction":h["weight_QD"],
                      "h_WL_fraction":h["weight_WL"],"Coulomb_direct_eV":correction,
                      "estimated_optical_eV":row["E_eV"]-correction[-1]}
    e1=r["states_e"][0]["eV"]
    v0=r["states_h"][0]["eV"]
    return r,{"case":name,"valence_span_eV":[by_h[-1]["eV"],v0],"e1_for_measured_eV":e1-TARGET,
             "number_electrons":len(r["states_e"]),"number_valence":len(by_h),
             "ground_gap_eV":r["baseline_pair"]["E_eV"],"max_transition_eV":max(p["E_eV"] for p in poss),
             "electron_ground_change_eV":float(e1-e_ground_full),"valence_ground_change_eV":float(v0-v_ground_full),
             "baseline_ground_change_eV":float((e1-v0)-(e_ground_full-v_ground_full)),
             "potential_max_change_V":max_phi,"bandedges_max_change_eV":max_edge,
             "strongest_QD_localization":hb[0],"selected":result,"windows":close}


def draw(cases):
    fig,axes=plt.subplots(len(cases),2,figsize=(12,3.5*len(cases)),sharex="col",layout="constrained")
    for i,(r,summary) in enumerate(cases):
        v=r["states_h"]
        e1=[p for p in r["pairs"] if p["e"]==1]
        other=[p for p in r["pairs"] if p["e"]!=1]
        a,b=axes[i]
        a.scatter([h["eV"] for h in v],[100*h["weight_WL"] for h in v],s=12,c="#299185",label="Inside WL")
        a.scatter([h["eV"] for h in v],[100*h["weight_QD"] for h in v],s=12,c=COLORS[i],label="Inside QD")
        a.axvline(summary["e1_for_measured_eV"],ls="--",color="#283942",label="Target for ground electron")
        a.set(ylabel="Hole probability (%)",title=f"{summary['case']} · {len(v)} states",ylim=(-2,103))
        a.legend(fontsize=8,loc="center left")
        for use,color,label in ((other,"#98aab2","Excited electrons"),(e1,COLORS[i],"Ground electron")):
            b.scatter([p["E_eV"] for p in use],[max(1e-23,p["inplane_M2"]) for p in use],s=11,c=color,label=label,alpha=.75)
        b.axvspan(TARGET-.025,TARGET+.025,color="#eededf",alpha=.45)
        b.axvline(TARGET,color="#833a40",ls="--",label="15 K TRPL max")
        b.set(yscale="log",ylabel="In-plane |M|² (eV² nm²)",title="Transitions near the measured peak")
        b.yaxis.set_minor_formatter(NullFormatter())
        b.legend(fontsize=8)
        for ax in (a,b):
            ax.grid(alpha=.19)
    axes[-1,0].set_xlabel("Valence state energy (eV)")
    axes[-1,1].set_xlabel("Single-particle transition (eV)")
    fig.suptitle("1541 at 15 K · same structure, different lateral quantum domains")
    fig.savefig(PLOTS/"01_valence_domain_check.png",dpi=175)
    plt.close(fig)


if __name__=="__main__":
    PLOTS.mkdir(exist_ok=True)
    cases=[reduce_case(name) for name in sys.argv[1:]]
    if len(cases)>=2:
        draw(cases)
    output={"experimental_TRPL_eV":TARGET,"runs":[r for _,r in cases],
            "notes":"Square walls at the displayed numerical quantum domain only, with unchanged physical structure, same z limits and same device grid. Optical matrix elements from the reused spinor/Kane model. Positions and transition strengths may depend on artificial confinement. Comparison windows are inspection ranges, not error bars. For Coulomb magnitude use frozen nextnano electron and hole densities, static effective permittivity and two interpolation meshes. No alignment, spectral smoothing, probability clipping, normalization of spectra, or fit. The logarithmic plot floors visual intensity at 1e-23 only; original numerical values are preserved."}
    (HERE/"crosscheck.json").write_text(json.dumps(output,indent=2,allow_nan=False)+"\n")
    for _,r in cases:
        print({key:value for key,value in r.items() if key not in ("selected","windows","strongest_QD_localization")})
        print("Maximum QD state",r["strongest_QD_localization"])
        print("25 meV window",r["windows"]["25meV"])
        for role,state in r["selected"].items():
            print(role,state)

