from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator,NullFormatter
import numpy as np
from scipy.interpolate import RegularGridInterpolator

from analyze_native import HERE, PLOTS, REFERENCE, SPEC, previous, BLUE, RED, TEAL

PREV=HERE.parent/"2026-12-05_InGaN_PLE_optical_edges"
BASE=json.loads((PREV/"qd.json").read_text())
NAMES=[
    ("1541_shape_low","Shape · low"),
    ("1541_shape_mid","Shape · mid"),
    ("1541_qd_in22","QD In 22%"),
    ("1541_qd_in28","QD In 28%"),
    ("1541_wl_thick","WL 2.16 nm"),
    ("1541_wl_in17","WL In 17%"),
    ("1541_wl_in23","WL In 23%"),
]


def separation(folder,g):
    gate=folder/"bias_00000"
    q=gate/"Quantum"/"active"
    axes,vol,_,p_e,_=previous.get_state(q/"Gamma",1,g)
    _,_,_,p_h,_=previous.get_state(q/"kp6",1,g)
    g_axes,(values,)=previous.field(gate/"potential.fld")
    evaluator=RegularGridInterpolator(g_axes[::-1],values,method="linear")
    x,y,z=axes
    xyz=np.stack(np.meshgrid(z,y,x,indexing="ij"),axis=-1)
    dz=float(np.sum(vol*(p_e-p_h)*z[:,None,None]))
    rel=float(-np.sum(vol*(p_e-p_h)*evaluator(xyz)))
    return {"electron_minus_hole_z_nm":dz,"static_potential_contribution_to_transition_eV":rel}


def gather():
    ref=BASE["selected"]["highest_valence"]
    out=[{"case":"baseline","label":"Baseline","transition_eV":ref["transition"]["E_e_minus_E_v_eV"],
          "hole_QD_fraction":ref["state"]["weight_QD"],"hole_WL_fraction":ref["state"]["weight_WL"],
          "inplane_M2":ref["transition"]["in_plane_mean_abs_M2_eV2_nm2"],
          "electron_z_nm":None,"hole_z_nm":None,
          **separation(PREV/"1541_QD_48",SPEC["native_deep"]["geometry"])}]
    for name,label in NAMES:
        path=HERE/f"{name}_native.json"
        if not path.is_file():
            continue
        r=json.loads(path.read_text())
        p=r["baseline_pair"]
        e,h=r["states_e"][0],r["states_h"][0]
        out.append({"case":name,"label":label,"transition_eV":p["E_eV"],"hole_QD_fraction":h["weight_QD"],
                    "hole_WL_fraction":h["weight_WL"],"inplane_M2":p["inplane_M2"],
                    "electron_z_nm":e["average_z_nm"],"hole_z_nm":h["average_z_nm"],
                    **separation(HERE/name,SPEC["cases"][name]["geometry"])})
    for r in out:
        r["difference_from_baseline_eV"]=r["transition_eV"]-out[0]["transition_eV"]
        r["difference_from_TRPL_eV"]=r["transition_eV"]-REFERENCE
    (HERE/"sensitivity_summary.json").write_text(json.dumps({"TRPL_max_eV":REFERENCE,"rows":out,
        "method":"For comparable sensitivity use ground electron and highest valence state in each native output. Excited states and occupation may differ. Compute energy differences inside each same-case reference. Position and electrostatic contribution use the probability-weighted native potential, trilinearly interpolated. Static contribution is a fixed-density expectation, not an estimate of a zero-field solve. No broadening, exciton correction, shift or fit."},indent=2,allow_nan=False)+"\n")
    return out


def draw(out):
    fig, axs=plt.subplots(1,3,figsize=(13,5),layout="constrained",sharey=True)
    y=np.arange(len(out))
    label=[r["label"] for r in out]
    v0=out[0]["transition_eV"]
    a,b,c=axs
    a.hlines(y,v0,[r["transition_eV"] for r in out],color=BLUE)
    a.scatter([r["transition_eV"] for r in out],y,color=BLUE,zorder=3)
    a.axvline(REFERENCE,color=RED,ls="--",label="1541 TRPL max")
    a.axvline(v0,color="#829099",ls=":",label="Baseline model")
    a.set(xlabel="Single-particle transition (eV)",title="A  Electron and hole ground states")
    a.set_yticks(y,label)
    a.invert_yaxis()
    a.legend(fontsize=8,loc="lower right")
    b.scatter([100*r["hole_QD_fraction"] for r in out],y,color=RED,label="QD")
    b.scatter([100*r["hole_WL_fraction"] for r in out],y,color=TEAL,label="WL")
    b.set(xlabel="Hole probability (%)",title="B  Hole localization",xlim=(-3,103))
    b.legend(fontsize=8)
    c.scatter([max(1e-25,r["inplane_M2"]) for r in out],y,color=BLUE)
    c.set(xscale="log",xlabel="In-plane |M|² (eV² nm²)",title="C  Optical transition strength")
    c.xaxis.set_major_locator(LogLocator(base=10))
    c.xaxis.set_minor_formatter(NullFormatter())
    for ax in axs:
        ax.grid(alpha=.23)
    fig.suptitle("1541 at 15 K · one-input-at-a-time 3D sensitivity")
    fig.savefig(PLOTS/"03_3D_parameter_sensitivity.png",dpi=175)


if __name__=="__main__":
    data=gather()
    draw(data)
    print(json.dumps(data,indent=2,ensure_ascii=False))

