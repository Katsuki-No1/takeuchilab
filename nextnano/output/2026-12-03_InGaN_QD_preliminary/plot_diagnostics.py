from __future__ import annotations

import json
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch, Rectangle
import numpy as np

OUT = Path(__file__).resolve().parent
REPO = OUT.parents[2]
SPEC = json.loads((REPO/"nextnano/input"/OUT.name/"parameters.json").read_text())
MATERIALS = ("GaN","WL_In20","QD_In25","Barrier_Al10","Barrier_Al20")
COLORS = ("#d6dee5","#82d4cb","#2f857d","#e9a954","#bd722c")
SAMPLES = ("1537","1541","1542")


def tab(path):
    return np.loadtxt(path,skiprows=1,ndmin=2)


def fld_scalar(path):
    raw=path.read_bytes()
    header_end=re.search(rb"(?m)^coord 3 [^\r\n]+",raw[:16384]).end()
    head=raw[:header_end].decode("ascii")
    sizes=tuple(int(re.search(rf"(?m)^dim{i}\s*=\s*(\d+)",head)[1]) for i in (1,2,3))
    coords=[]
    for i,size in enumerate(sizes,1):
        offset=int(re.search(rf"(?m)^coord {i} .*?skip=(\d+)",head)[1])
        coords.append(np.frombuffer(raw,dtype="<f8",count=size,offset=offset))
    offset=int(re.search(r"(?m)^variable 1 .*?skip=(\d+)",head)[1])
    assert re.search(r"(?m)^data\s*=\s*double",head)
    assert all(np.all(np.diff(v)>0) for v in coords),path
    values=np.frombuffer(raw,dtype="<f8",count=int(np.prod(sizes)),offset=offset)
    return coords,values.reshape(sizes[::-1])


def volume_weights(axis):
    intervals=np.diff(axis)
    weights=np.zeros_like(axis)
    weights[:-1]+=0.5*intervals
    weights[1:]+=0.5*intervals
    return weights


def masks(depth, g, radial2=None):
    wl=np.zeros_like(depth,dtype=bool)
    dot=np.zeros_like(depth if radial2 is None else depth+radial2,dtype=bool)
    for index in range(3):
        z=index*g["pitch_nm"]+g["AlGaN_nm"]
        z_dot=z+g["WL_nm"]
        wl|=(depth>=z)&(depth<z_dot)
        if radial2 is not None:
            eta=(depth-z_dot)/g["h_nm"]
            dot|=(eta>=0)&(eta<=1)&(eta**2+radial2/(g["D_nm"]*0.5)**2<=1)
    return wl,dot


def spatial_fractions(mode, case, folder, state, column, g):
    if mode == "WL":
        z,prob=column
        w=volume_weights(z)*prob
        wl,_=masks(z,g)
        return float(w[wl].sum()/w.sum()),0.,float(w.sum())
    (x,y,z),prob=fld_scalar(folder/f"probability_k00000_{state:04d}.fld")
    depth=z[:,None,None]
    radial2=x[None,None,:]**2+y[None,:,None]**2
    wl,dot=masks(depth,g,radial2)
    w=prob*volume_weights(z)[:,None,None]*volume_weights(y)[None,:,None]*volume_weights(x)[None,None,:]
    total=w.sum()
    return float(w[wl[:,0,0],:,:].sum()/total),float(w[dot].sum()/total),float(total)


def analyze(case, packed):
    sample=case.split("_",1)[0]
    mode="QD" if "_QD" in case else "WL"
    folder=OUT/case
    if not (folder/"job_done.txt").exists():
        return None
    g=SPEC["geometry"][sample]
    bias=folder/"bias_00000"
    line="_1d_axis" if mode=="QD" else ""
    b=tab(bias/f"bandedges{line}.dat")
    packed[f"{case}_bandedges"]=b
    q=bias/"Quantum/active"
    valence_band="HH" if case.endswith("_HH") else "kp6"
    notes={"case":case,"valence_model":valence_band}
    for band,key in (("Gamma","electron"),(valence_band,"valence")):
        f=q/band
        energies=tab(f/"energy_spectrum_k00000.dat")
        probs=tab(f/f"probabilities_k00000{line}.dat")
        packed[f"{case}_{key}_profiles"]=probs
        rows=[]
        for index,(state,energy) in enumerate(energies,1):
            assert state==index
            wl,dot,norm=spatial_fractions(mode,case,f,index,(probs[:,0],probs[:,index]),g)
            rows.append({"index":index,"energy_eV":float(energy),"weight_WL":wl,
                         "weight_QD":dot,"integral_before_weight_normalization":norm})
        rows.sort(key=lambda r:r["energy_eV"],reverse=key=="valence")
        sub=next((r for r in rows if r["weight_QD" if mode=="QD" else "weight_WL"]>=0.5),None)
        most_localized=max(rows,key=lambda r:r["weight_QD" if mode=="QD" else "weight_WL"])
        notes[key]={"frontier":rows[0],"first_majority_localized":sub,
                    "most_localized":most_localized,"states":rows}
    e=notes["electron"]["frontier"]
    v=notes["valence"]["frontier"]
    notes["frontier_gap_eV"]=e["energy_eV"]-v["energy_eV"]
    transition_dir = next(q.glob(f"Gamma_{valence_band}"), None)
    if transition_dir is None:
        transition_dir = next(q.glob(f"{valence_band}_Gamma"))
    overlap=tab(transition_dir/"overlap_integrals_k00000.txt")
    trans=tab(transition_dir/"transition_energies_k00000.txt")
    packed[f"{case}_overlap"]=overlap
    packed[f"{case}_transitions"]=trans
    same=(overlap[:,0]==e["index"])&(overlap[:,1]==v["index"])
    notes["frontier_envelope_overlap_squared"]=float(overlap[same,3][0])
    le=notes["electron"]["first_majority_localized"]
    lv=notes["valence"]["first_majority_localized"]
    if le and lv:
        pair=(overlap[:,0]==le["index"])&(overlap[:,1]==lv["index"])
        notes["region_localized_gap_eV"]=le["energy_eV"]-lv["energy_eV"]
        notes["region_localized_envelope_overlap_squared"]=float(overlap[pair,3][0])
    if mode=="WL":
        notes["max_carrier_density_1e18_cm3"]={
            key:float(np.max(tab(bias/f"density_{key}.dat")[:,1]))
            for key in ("electron","hole")
        }
    else:
        candidate=bias/"density_electron.fld"
        if candidate.exists():
            notes["max_carrier_density_1e18_cm3"]={
                key:float(np.max(fld_scalar(bias/f"density_{key}.fld")[1]))
                for key in ("electron","hole")
            }
    return notes


def material_slice(case, packed, ax):
    f=OUT/case/"Structure"
    names={int(s.split(maxsplit=1)[0]):s.split(maxsplit=1)[1] for s in
           (f/"material_indices.txt").read_text().splitlines()[1:] if s.strip()}
    (x,y,z), ids=fld_scalar(f/"materials.fld")
    iy=int(np.argmin(abs(y)))
    matrix=ids[:,iy,:]
    decoded=np.full(matrix.shape,-1,dtype=int)
    for code,name in names.items():
        if name in MATERIALS:
            decoded[matrix==code]=MATERIALS.index(name)
    assert decoded.min()>=0
    packed[f"{case}_slice_x"]=x
    packed[f"{case}_slice_z"]=z
    packed[f"{case}_slice_material_index"]=decoded
    ax.pcolormesh(x,z,decoded,cmap=ListedColormap(COLORS),vmin=-.5,vmax=4.5,shading="nearest")
    ax.axvline(0,ls=":",color="#263442",lw=0.9)
    q=SPEC["geometry"][case.split("_",1)[0]]["central_quantum_box_nm"]
    ax.add_patch(Rectangle((q["x"][0],q["z"][0]),np.diff(q["x"])[0],np.diff(q["z"])[0],
                           fill=False,ls="--",lw=1.1,ec="#263442"))
    ax.set(title=f"{case[:4]} | materials at y={y[iy]:.2f} nm",
           xlabel="x (nm)",ylabel="z (nm)")
    return float(y[iy])


def plot(cases, packed, mode, path):
    if not cases:
        return
    num_cols=3 if mode=="QD" else 2
    fig,axs=plt.subplots(len(cases),num_cols,squeeze=False,figsize=(num_cols*4.15,len(cases)*3.15),
                         layout="constrained")
    bounds=(min(packed[f"{row['case']}_bandedges"][:,0].min() for row in cases),
            max(packed[f"{row['case']}_bandedges"][:,0].max() for row in cases))
    for row, axes in zip(cases,axs):
        case=row["case"]
        b=packed[f"{case}_bandedges"]
        if mode=="QD":
            row["material_slice_y_nm"]=material_slice(case,packed,axes[0])
        band,prob=axes[-2:]
        sample=case[:4]
        g=SPEC["geometry"][sample]
        for period in range(3):
            start=period*g["pitch_nm"]
            layer_end=start+g["AlGaN_nm"]
            for ax in (band,prob):
                ax.axvspan(start,layer_end,color=COLORS[3],alpha=.30,lw=0)
                ax.axvspan(layer_end,layer_end+g["WL_nm"],color=COLORS[1],alpha=.40,lw=0)
                if mode == "QD":
                    ax.axvspan(layer_end+g["WL_nm"],layer_end+g["WL_nm"]+g["h_nm"],
                               color=COLORS[2],alpha=.12,lw=0)
        if g["AlGaN_nm"]:
            for ax in (band,prob):
                ax.axvspan(3*g["pitch_nm"],3*g["pitch_nm"]+g["AlGaN_nm"],
                           color=COLORS[3],alpha=.30,lw=0)
        band.plot(b[:,0],b[:,1],label="CB Gamma",color="#006c99")
        band.plot(b[:,0],b[:,2:].max(axis=1),label="VB top",color="#ad4f20")
        for key,color in (("electron","#006c99"),("valence","#ad4f20")):
            level=row[key]["first_majority_localized"] or row[key]["frontier"]
            band.axhline(level["energy_eV"],color=color,linestyle=":",lw=1)
            data=packed[f"{case}_{key}_profiles"]
            prob.plot(data[:,0],data[:,level["index"]],color=color,
                      label=f"{key} #{level['index']}")
            row[key]["display_state_index"]=level["index"]
        for ax in (band,prob):
            ax.set(xlim=bounds,xlabel="Growth axis (nm)")
            ax.legend(fontsize=8)
            ax.grid(alpha=.17)
        band.set(ylabel="Energy (eV)",title=f"{sample} | Band edges")
        prob.set(ylabel=r"$|\psi|^2$ ("+("nm$^{-3}$" if mode=="QD" else "nm$^{-1}$")+")",
                 title=f"{sample} | State probability ({row['valence_model']})")
    fig.suptitle("Provisional InGaN model at 15 K — "+("3D semiellipsoids" if mode=="QD" else "1D WL-only stack"))
    names=("GaN","WL","QD","AlGaN (10%)","AlGaN (20%)") if mode=="QD" else ("WL","AlGaN")
    palette=COLORS if mode=="QD" else (COLORS[1],COLORS[3])
    fig.legend([Patch(facecolor=c) for c in palette],names,
               loc="outside lower center",ncols=len(names),fontsize=8,frameon=False)
    fig.savefig(path,dpi=170)
    plt.close(fig)


def check_database(folder):
    echo=(folder/"simulation_database.txt").read_text(encoding="utf-8",errors="replace")
    blocks=dict(re.findall(r'(?ms)^binary_wz\s*\{\s*name\s*=\s*"([^"]+)"(.*?)^\}',echo))
    scalar={"a":"lattice_a","c":"lattice_c","static_a":"epsilon_perpendicular",
            "static_c":"epsilon_parallel","e31":"e31","e33":"e33","e15":"e15",
            "p1":"Psp","bandoffset":"bandoffset","bandgap":"Eg_0K",
            "bandgap_beta":"varshni_beta","defpot_absolute_l":"ac_l","defpot_absolute_t":"ac_t",
            **{f"c{i}":f"C{i}" for i in (11,12,13,33,44)},**{f"A{i}":f"A{i}" for i in range(1,7)}}
    book={}
    for name,v in SPEC["materials"].items():
        if name not in blocks:
            continue
        block=blocks[name]
        actual={key:float(re.search(rf"(?m)^\s*{key}\s*=\s*([-0-9.Ee+]+)",block)[1])
                for key in scalar}
        for key, field in scalar.items():
            assert np.isclose(actual[key],v[field],rtol=1e-8,atol=1e-10),(folder,name,key,actual[key],v[field])
        gamma=re.search(r"(?ms)^\s*Gamma\s*\{([^}]+)\}",block)[1]
        for key,field in (("mass_l","me_parallel"),("mass_t","me_perpendicular"),
                          ("bandgap_alpha","varshni_alpha")):
            result=float(re.search(rf"(?m)^\s*{key}\s*=\s*([-0-9.Ee+]+)",gamma)[1])
            expected=v[field]*(1e-3 if key=="bandgap_alpha" else 1)
            assert np.isclose(result,expected,rtol=1e-8,atol=1e-10),(folder,name,key,result,expected)
            actual[key]=result
        for key, expected in (("delta",v["delta"]),("defpotentials",[v[f"D{i}"] for i in range(1,7)])):
            measured=[float(x) for x in re.search(rf"\b{key}\s*=\s*\[([^]]+)\]",block)[1].split(",")]
            assert np.allclose(measured,expected,rtol=1e-8,atol=1e-10),(folder,name,key,measured,expected)
            actual[key]=measured
        book[name]=actual
    assert "GaN" in book and len(book)>=2,folder
    return book


def bulk_check(packed):
    data=tab(OUT/"material_check/bias_00000/bandedges.dat")
    packed["bulk_bandedges"]=data
    results={}
    for i,(name,expected) in enumerate(SPEC["materials"].items()):
        row=data[np.argmin(abs(data[:,0]-(i*8+4)))]
        vbm=float(max(row[2:]))
        gap=float(row[1]-vbm)
        assert abs(vbm-expected["Evmax"])<1e-7
        assert abs(gap-expected["gap_at_T"])<1e-7
        results[name]={"material_center_nm":float(row[0]), "calculated_VBM_eV":vbm,
                       "expected_VBM_eV":expected["Evmax"], "calculated_gap_eV":gap,
                       "expected_gap_eV":expected["gap_at_T"]}
    return results


def main():
    packed={}
    summaries={}
    viz=OUT/"visualize"
    viz.mkdir(exist_ok=True)
    for mode in ("WL","QD","QD_HH"):
        suffix = "QD_center" if mode == "QD" else mode
        candidates=[analyze(f"{sample}_{suffix}",packed) for sample in SAMPLES]
        completed=[case for case in candidates if case is not None]
        plot(completed,packed,"WL" if mode=="WL" else "QD",viz/f"{mode}_diagnostics.png")
        for row in completed:
            summaries[row["case"]]=row
            print(row["case"],"frontier gap",round(row["frontier_gap_eV"],5),
                  "localized gap",row.get("region_localized_gap_eV"),
                  "e localized",row["electron"]["first_majority_localized"],
                  "v localized",row["valence"]["first_majority_localized"])
    bulk = bulk_check(packed)
    np.savez_compressed(OUT/"plot_data.npz",**packed)
    (OUT/"diagnostics.json").write_text(json.dumps({
        "calculation_results":summaries,
        "bulk_check":bulk,
        "verified_database_echo":{name:check_database(OUT/name) for name in ["material_check",*summaries]},
        "methods":"Raw solver outputs without smoothing, fitting, clipping, shifting of energy reference or waveform renormalization. VB top is max(HH,LH,SO). Localization weights are trapezoidal integrals over analytic geometric masks divided by total grid-integrated probability (reported). The majority criterion is 0.5. Lowest electron and highest valence are frontier states. Material map uses solver index at nearest saved y to 0; probability line is the solver's central axis. Plot uses first majority-localized state if available, else frontier. Overlap output is the dimensionless squared envelope-overlap metric, not a bulk dipole or optical rate."
    },indent=2,allow_nan=False)+"\n")
if __name__=="__main__":
    main()

