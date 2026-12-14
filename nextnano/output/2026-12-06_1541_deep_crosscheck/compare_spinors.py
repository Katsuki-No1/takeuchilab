from __future__ import annotations

from itertools import product
import json

import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import RegularGridInterpolator

from analyze_crosscheck import HERE, PLOTS, SPEC, old


def core_projection():
    left="1541_xyp75"
    right="1541_xyp95"
    label_order=[f"{label}{spin}" for spin,label in product((1,2),"xyz")]
    summary=json.loads((HERE/"crosscheck.json").read_text())
    cases={r["case"]:r for r in summary["runs"]}
    left_info=json.loads((HERE/f"{left}_native.json").read_text())
    left_q=HERE/left/"bias_00000"/"Quantum"/"active"/"kp6"
    right_q=HERE/right/"bias_00000"/"Quantum"/"active"/"kp6"
    ax,_=old.previous.amplitude(left_q,1,label_order[0])
    x,y,z=ax
    zz,yy,xx=np.meshgrid(z,y,x,indexing="ij")
    coordinates=np.stack((zz,yy,xx),axis=-1)
    dv=old.previous.weights(z)[:,None,None]*old.previous.weights(y)[None,:,None]*old.previous.weights(x)[None,None,:]
    rows=[]
    used=set()
    for group,r in cases[right]["selected"].items():
        j=r["h"]
        if j in used:
            continue
        used.add(j)
        larger=[]
        for label in label_order:
            ax_right,f=old.previous.amplitude(right_q,j,label)
            larger.append(RegularGridInterpolator(ax_right[::-1],f,method="linear")(coordinates))
        right_norm=float(sum(np.sum(dv*abs(f)**2) for f in larger))
        if not right_norm:
            continue
        nearby=[state for state in left_info["states_h"] if abs(state["eV"]-r["h_eV"])<=.025]
        candidates=[]
        for entry in nearby:
            inner=0j
            for label,v in zip(label_order,larger):
                _,f=old.previous.amplitude(left_q,entry["index"],label)
                inner+=np.sum(f.conj()*v*dv)
            candidates.append({"h":entry["index"],"eV":entry["eV"],"delta_from_larger_eV":entry["eV"]-r["h_eV"],
                               "projection_weight":float(abs(inner)**2/right_norm)})
        rows.append({"role":group,"large_h":j,"large_h_eV":r["h_eV"],"right_weight_in_left_box":right_norm,
                     "sum_window_projection":sum(c["projection_weight"] for c in candidates),
                     "three_strongest":sorted(candidates,key=lambda c:c["projection_weight"],reverse=True)[:3],
                     "all_window_states":candidates})
    result={"large":right,"small":left,
            "method":"Trilinearly interpolate the large-box valence spinor on the small-box coordinates. Sum complex amplitude products over all six components before taking the squared modulus. Trapezoidal volume integration; normalize by the norm of the restricted large-box state. Sum overlaps across all small-domain states within 25 meV of the large-domain state to reduce sensitivity to degeneracy.",
            "rows":rows}
    (HERE/"spinor_domain_overlap.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    for r in rows:
        print({k:v for k,v in r.items() if k!="all_window_states"})
    match=next((r for r in rows if r["role"]=="e1_for_coulomb_shift" and r["three_strongest"]),None)
    if match is None:
        match=next((r for r in rows if r["three_strongest"]),None)
    if match is not None:
        draw_match(match,left,left_q,right,right_q)


def draw_match(r,left,lq,right,rq):
    fig,axs=plt.subplots(1,2,figsize=(10,4.6),sharex=True,sharey=True,layout="constrained")
    left_id=r["three_strongest"][0]["h"]
    plotted={}
    for title,case,q,index in (("Smaller domain",left,lq,left_id),("Larger domain",right,rq,r["large_h"])):
        g=SPEC["cases"][case]["geometry"]
        (x,y,z),_,mask,p,_=old.previous.get_state(q,index,g)
        density=np.sum(p*old.previous.weights(y)[None,:,None],axis=1)
        b=g["pitch_nm"]+g["AlGaN_nm"]
        plotted[title]=(x,z,density,mask[:,np.argmin(abs(y)),:]==3,b,b+g["WL_nm"],index)
    vmax=max(np.max(record[2]) for record in plotted.values())
    packed={}
    for i,(ax,(title,(x,z,density,outline,b,t,index))) in enumerate(zip(axs,plotted.items())):
        view=ax.pcolormesh(x,z,density,shading="auto",vmin=0,vmax=vmax,cmap="magma")
        ax.contour(x,z,outline.astype(float),levels=[.5],colors="white",linewidths=.8)
        ax.axhspan(b,t,color="#c2f0ea",alpha=.2)
        ax.set(title=f"{title} · valence state {index}",xlabel="Lateral x (nm)")
        packed.update({f"{i}_{key}":value for key,value in {"x":x,"z":z,"density":density,"QD_mask":outline}.items()})
    axs[0].set_ylabel("Growth z (nm)")
    fig.colorbar(view,ax=axs,label="Probability density integrated over y (nm⁻²)")
    fig.suptitle("1541 · valence state matched by spinor overlap")
    fig.savefig(PLOTS/"02_matched_valence_wavefunctions.png",dpi=175)
    np.savez_compressed(HERE/"matched_wavefunctions_data.npz",**packed)


if __name__=="__main__":
    core_projection()

