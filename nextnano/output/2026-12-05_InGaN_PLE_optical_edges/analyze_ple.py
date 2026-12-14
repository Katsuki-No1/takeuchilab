from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import roots_laguerre

OUT = Path(__file__).resolve().parent
REPO = OUT.parents[2]
IN = REPO / "nextnano" / "input" / OUT.name
PREV = OUT.parent / "2026-12-03_InGaN_QD_escape_optics"
sys.path.insert(0, str(PREV))
import analyze as old

CASES = json.loads((IN / "parameters.json").read_text(encoding="utf-8"))["cases"]
PLOT = OUT / "visualize"
K = old.HBAR2_M2
COLORS = {"electron":"#1b688b", "hole":"#a14c47", "wl":"#187c6b", "al":"#f1d3a8"}


def tab(path):
    return np.loadtxt(path, skiprows=1, ndmin=2)


def widths(z, lo=-np.inf, hi=np.inf):
    # Split each nonuniform segment using exact integrals of linear hat functions.
    a, b = z[:-1], z[1:]
    left = np.minimum(np.maximum(lo, a), b) - a
    right = np.maximum(left, np.minimum(np.maximum(hi, a), b)-a)
    area_right = (right**2-left**2)/(2*(b-a))
    area_left = right-left-area_right
    return np.r_[area_left,0]+np.r_[0,area_right]


def material_weights(z, g):
    weights = np.zeros((4,len(z)))
    al, wl, pitch = g["AlGaN_nm"], g["WL_nm"], g["pitch_nm"]
    for layer in range(4):
        if al:
            weights[1] += widths(z, layer*pitch, layer*pitch+al)
        if layer < 3:
            weights[2] += widths(z, layer*pitch+al, layer*pitch+al+wl)
    weights[0] = widths(z)-weights.sum(axis=0)
    weights[3] = widths(z, pitch+al, pitch+al+wl)
    return weights


def wf(path, components):
    a = tab(path)
    c = a[:,1::2]+1j*a[:,2::2]
    return a[:,0],c.reshape(len(a),-1,components)


def edge_states(z,e,v,case):
    g = case["geometry"]
    w = material_weights(z,g)
    d = widths(z)
    ep, coeff = old.p_coefficients(g)
    en = (abs(e[:,:,0])**2).T
    ho = (abs(v)**2).sum(axis=2).T
    np.testing.assert_allclose(en@d,1,atol=2e-6)
    np.testing.assert_allclose(ho@d,1,atol=2e-6)
    # In planar inputs simulation x is the c axis.
    # In a no-Al or zero-Al case the corresponding interval uses GaN coefficients.
    ke = w[:3].T@coeff[:3,:]
    matrices = np.stack([
        sum(abs(e[:,:,0].conj().T@(v[:,:,index]*ke[:,a,None]))**2 for index in [xyz, xyz+3])
        for xyz,a in enumerate((0,1,1))
    ],axis=0)
    return en,ho,w,matrices


def exciton(z, ep, hp, mu, eps_a, eps_c):
    nodes, weights_laguerre = roots_laguerre(64)
    dz2 = (z[:,None]-z[None,:])**2*eps_a/eps_c
    joint = np.outer(ep,hp)
    coulomb = 1.43996455/np.sqrt(eps_a*eps_c)

    def energy(log_a):
        a = np.exp(log_a)
        kernel = sum(w*u/np.sqrt((u*a/2)**2+dz2) for u,w in zip(nodes,weights_laguerre))
        return K/(mu*a*a)-coulomb*np.sum(kernel*joint)

    result = minimize_scalar(energy,bounds=(np.log(.25),np.log(100)),method="bounded")
    return {"binding_eV":float(-result.fun),"inplane_radius_nm":float(np.exp(result.x)),
            "reduced_mass_m0":float(mu),"eps_a":eps_a,"eps_c":eps_c}


def planar(name):
    case = CASES[name]
    g = case["geometry"]
    folder = OUT / name / "bias_00000"
    q = folder/"Quantum"/"active"
    z,e = wf(q/"Gamma"/"amplitudes_k00000.dat",1)
    zv,v = wf(q/"kp6"/"amplitudes_k00000_SXYZ.dat",6)
    np.testing.assert_array_equal(z,zv)
    es = tab(q/"Gamma"/"energy_spectrum_k00000.dat")[:e.shape[1],1]
    vs = tab(q/"kp6"/"energy_spectrum_k00000.dat")[:v.shape[1],1]
    native = tab(q/"Gamma_kp6"/"transition_energies_k00000.txt")
    np.testing.assert_allclose(native[:,2],es[native[:,0].astype(int)-1]-vs[native[:,1].astype(int)-1],rtol=5.1e-6,atol=1e-7)
    en,ho,w,m = edge_states(z,e,v,case)
    eweights = en@w.T
    hweights = ho@w.T
    mm = (m[1]+m[2])/2
    gaps = es[:,None]-vs[None,:]
    # Multi-period eigenstates can span several WLs; use total WL probability
    # and retain the central WL weights as a diagnostic.
    eligible = (eweights[:,2,None]>=.35) & (hweights[None,:,2]>=.50)
    central = (eweights[:,3,None]>=.35) & (hweights[None,:,3]>=.50)
    selection = 'central_WL' if (eligible & central & (mm>=1e-7)).any() else 'any_WL'
    if selection=='central_WL':
        eligible &= central
    if not eligible.any():
        raise ValueError(f"No WL pair in {name}")
    cutoff = max(1e-7,float(np.max(np.where(eligible,mm,0)))*.01)
    pairs = np.argwhere(eligible & (mm>=cutoff))
    pairs = sorted(pairs,key=lambda ij:gaps[tuple(ij)])
    i,j = pairs[0]
    degenerate = np.flatnonzero(abs(vs-vs[j])<1e-7)
    dp = folder/"QuantumDispersions"/"active"
    de = tab(dp/"Gamma"/"dispersion_inplane.dat")
    dv = tab(dp/"kp6"/"dispersion_inplane.dat")
    np.testing.assert_allclose([de[0,i+1],dv[0,j+1]],[es[i],vs[j]],atol=1e-8)
    de_step=de[1,i+1]-es[i]
    dv_step=vs[j]-np.mean(dv[1,degenerate+1])
    me=K*de[1,0]**2/de_step
    mh=K*dv[1,0]**2/dv_step
    mats=case["actual_material_values"]
    wl=mats[f"WL_In{round(g['WL_x']*100)}"]
    b=tab(folder/"bandedges.dat")
    bandgap=tab(folder/"bandgap.dat")
    expected=mats["GaN"]["gap_at_T"]
    np.testing.assert_allclose(bandgap[0,1],expected,atol=2e-6)
    mat_b=[] 
    m_ids=tab((OUT/name)/"Structure"/"materials.dat")
    for material in (OUT/name/"Structure"/"material_indices.txt").read_text().splitlines()[1:]:
        idx,label=material.split()
        cells=m_ids[m_ids[:,1]==int(idx),0]
        if not len(cells) or label not in mats:
            continue
        # Compare logged database values rather than comparing strained gaps with unstrained input.
        db=(OUT/name/"simulation_database.txt").read_text()
        import re
        part=re.split(r"\bbinary_wz\s*\{",db)
        records=[p for p in part if re.search(rf'\bname\s*=\s*"{re.escape(label)}"',p)]
        match=re.search(r"\bbandgap\s*=\s*([\d.eE+-]+)",records[-1])
        np.testing.assert_allclose(float(match[1]),mats[label]["Eg_0K"],atol=1e-7)
        mat_b.append(label)
    p_e=en[i]; p_h=ho[j]; dz=widths(z)
    bnd=None
    if 0.02<me<3 and .02<mh<10:
        bnd=exciton(z,p_e*dz,p_h*dz,me*mh/(me+mh),wl["epsilon_perpendicular"],wl["epsilon_parallel"])
    bias0=g["pitch_nm"]+g["AlGaN_nm"]
    central_al=(b[:,0]>=g["pitch_nm"]+1e-4)&(b[:,0]<bias0-1e-4) if g["AlGaN_nm"] else np.zeros(len(b),bool)
    central_ga=(b[:,0]>bias0+g["WL_nm"]+1e-4)&(b[:,0]<(2*g["pitch_nm"])-1e-4)
    localgap=b[:,1]-np.max(b[:,2:],axis=1)
    out=dict(sample=case["sample"],temperature_K=case["temperature_K"],wl_width_nm=g["WL_nm"],in_fraction=g["WL_x"],
             al_fraction=g["AlGaN_x"], energies_e_eV=es.tolist(), energies_v_eV=vs.tolist(),
             electron_weight_columns=["GaN","insert","all_WL","central_WL"], electron_weights=eweights.tolist(),
             hole_weights=hweights.tolist(), selection=selection, pair=[int(i+1),int(j+1)], E_wl_sp_eV=float(gaps[i,j]),
             candidates=[[int(ii+1),int(jj+1),float(gaps[ii,jj]),float(mm[ii,jj]),float(m[0,ii,jj])] for ii,jj in pairs],
             in_plane_M2_sum_valence_pair=float(mm[i,degenerate].sum()),c_axis_M2_sum_valence_pair=float(m[0,i,degenerate].sum()),
             matrix_cutoff_for_screen_eV2nm2=cutoff, exciton=bnd,
             unstrained_GaN_eV=float(expected),central_cap_direct_local_gap_eV=float(np.median(localgap[central_ga])),
             central_insert_local_direct_gap_eV=float(np.median(localgap[central_al])) if central_al.any() else None,
             mass_approx_me_mh_m0=[float(me),float(mh)], verified_material_database=list(mat_b))
    print(name, out["pair"],"E",round(out["E_wl_sp_eV"],5),"weights",np.round(eweights[i],3),np.round(hweights[j],3),
          "M",f"{out['in_plane_M2_sum_valence_pair']:.2g}","binding",bnd)
    return out,dict(z=z,e_density=p_e,h_density=p_h,edges=b,disp_e=de,disp_v=dv,TE=mm,TM=m[0])


def run_planar():
    PLOT.mkdir(exist_ok=True)
    results, arrays={},{}
    for name in CASES:
        if name.endswith("_48") or not (OUT/name/"job_done.txt").is_file():
            continue
        result,data = planar(name)
        results[name]=result
        arrays.update({name+"_"+key:value for key,value in data.items()})
    (OUT/"planar.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    np.savez_compressed(OUT/"planar_plot_data.npz",**arrays)
    return results,arrays


if __name__=="__main__":
    run_planar()

