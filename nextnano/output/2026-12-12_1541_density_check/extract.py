"""Adapted from 2026-12-11_1541_TEM_transfer/extract.py. Read the new controls and derive conditional optical and WL inputs."""
import hashlib
import json
import time
from pathlib import Path
from runpy import run_path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[3]
OUT=Path(__file__).resolve().parent
IN=ROOT/"nextnano/input"/OUT.name

def main():
    prev=OUT.parent
    ref=run_path(str(prev/"2026-12-06_1541_QD_In_sensitivity/analyze.py"))
    reader=ref["reader"]
    directional=run_path(str(ROOT/"scripts/compare_1541_al_directional.py"))
    manifest=json.loads((IN/"variants.json").read_text())
    assert hashlib.sha256((IN/"params_snapshot.csv").read_bytes()).hexdigest()==manifest["params_sha256"]
    results={}
    arrays={}
    for name in sorted(manifest["cases"],key=lambda n:not (OUT/n/"copy_complete.txt").is_file()):
        cfg=manifest["cases"][name]
        path=OUT/name
        deadline=time.monotonic()+1200
        while not (path/"copy_complete.txt").is_file():
            log=OUT/f"{name}.log"
            if log.is_file() and not log.read_text(encoding="utf-8-sig").startswith("Exit code: 0"):
                raise RuntimeError(f"nextnano run failed: {name}")
            if time.monotonic()>=deadline:
                raise TimeoutError(f"nextnano output unavailable: {name}")
            time.sleep(5)
        assert (path/"job_done.txt").exists() and (path/"copy_complete.txt").exists(),name
        assert (OUT/f"{name}.log").read_text(encoding="utf-8-sig").startswith("Exit code: 0"),name
        assert hashlib.sha256((path/f"{name}.nnp").read_bytes()).hexdigest()==cfg["sha256"]
        assert (path/f"{name}.nnp").read_bytes()==(IN/f"{name}.nnp").read_bytes()
        mat={k:ref["verified_qd_values"](path,k,v,25) for k,v in cfg["materials"].items()}
        g=cfg["geometry"]
        q=path/"bias_00000/Quantum/active"
        ecs=reader.table(q/"Gamma/energy_spectrum_k00000.dat")
        evs=reader.table(q/"kp6/energy_spectrum_k00000.dat")
        axes,vol,mask,pe,e=reader.get_state(q/"Gamma",1,g)
        labels=[int(s) for s,z in evs if evs[0,1]-z<=.001+1e-9]
        wl=mat["WL_In15"]
        eps=(wl["epsilon_perpendicular"]**2*wl["epsilon_parallel"])**(1/3)
        transitions=[]
        first_hole=first_direct=None
        for j in labels:
            ax,_,_,ph,h=reader.get_state(q/"kp6",j,g)
            for a,b in zip(axes,ax): np.testing.assert_array_equal(a,b)
            native=reader.table(q/"Gamma_kp6/transition_energies_k00000.txt")
            energies=ecs[0,1]-evs[j-1,1]
            np.testing.assert_allclose(native[(native[:,0]==1)&(native[:,1]==j),2],energies,atol=7e-6)
            optical=reader.transition(q,dict(e,energy_eV=float(ecs[0,1])),
                                      dict(h,energy_eV=float(evs[j-1,1])),g)
            comparison=ref["frozen_coulomb"](axes,pe,ph,eps,.30) if j==1 else None
            same_density=first_hole is not None and np.sum(abs(first_hole-ph)*vol)<1e-5
            direct=first_direct if same_density else ref["frozen_coulomb"](axes,pe,ph,eps,.22)
            if j==1:
                first_hole,first_direct=ph,direct
            m2=optical["in_plane_mean_abs_M2_eV2_nm2"]
            transitions.append(dict(h=h,raw_eV=float(energies), corrected_eV=float(energies-direct),
                                    direct_eV=float(direct),direct_coarse_eV=comparison,reused_degenerate_density=bool(same_density),inplane_M2=m2))
            if j==1:
                y=axes[1]
                arrays[f"{name}/hole_xz"]=np.sum(ph*reader.weights(y)[None,:,None],axis=1)
        xyz,names,ec,ev=reader.device(path)
        x,y,z=xyz
        j=np.argmin(abs(y)); i=np.argmin(abs(x-20))
        p=g["pitch_nm"]; bottom=p+g["AlGaN_nm"]; top=bottom+g["WL_nm"]
        assert not np.any(np.char.startswith(names[:,j,i],"QD_"))
        mass=np.array([mat[m]["me_parallel"] for m in names[:,j,i]])
        refs=[]
        for lateral in (18.5,20.,21.5):
            i=np.argmin(abs(x-lateral))
            for margin in (2.5,3.5):
                indices=(z>=bottom-margin)&(z<=top+margin)
                labels_line=names[indices,j,i]
                assert not np.any(np.char.startswith(labels_line,"QD_"))
                mass=np.array([mat[m]["me_parallel"] for m in labels_line])
                levels,prob,density=directional["confined_reference"](
                    z[indices],ec[indices,j,i],mass,labels_line=="WL_In15")
                match=np.flatnonzero((prob>=.5)&(levels<max(ec[indices&(z<bottom),j,i])))
                if len(match):
                    k=match[0]
                    refs.append(dict(energy_eV=float(levels[k]),x_nm=float(x[i]),margin_nm=margin,
                                     WL_weight=float(prob[k])))
                    arrays[f"{name}/WL_cut_{lateral}_{margin}"]=np.column_stack(
                        (z[indices],ec[indices,j,i],density[:,k]))
        if not refs:
            raise RuntimeError(f"{name}: no qualifying local WL electron resonance")
        chosen=min(refs,key=lambda r:abs(r["x_nm"]-20)+10*abs(r["margin_nm"]-3.5))
        delta=chosen["energy_eV"]-float(ecs[0,1])
        if delta<=0 or e["weight_QD"]<.5:
            raise RuntimeError(f"{name}: electron state does not support the assumed thermal escape")
        wavelength=1239.841984/np.average([r["corrected_eV"] for r in transitions],
                                          weights=[r["inplane_M2"] for r in transitions])
        result=dict(case=name,TEM=cfg["TEM"],material_check=mat,input_sha256=cfg["sha256"],
                    electron=e,electron_eV=float(ecs[0,1]),WL_minus_QD_eV=delta,WL_reference=chosen,
                    WL_reference_checks=refs,wavelength_nm=wavelength,photon_eV=1239.841984/wavelength,
                    radiative_proxy=float(np.mean([r["corrected_eV"]*r["inplane_M2"] for r in transitions])),
                    transitions=transitions)
        results[name]=result
        arrays[f"{name}/x_nm"]=axes[0]
        arrays[f"{name}/z_nm"]=axes[2]
        arrays[f"{name}/QD_xz"]=mask[:,np.argmin(abs(axes[1])),:]==3
        arrays[f"{name}/WL_xz"]=mask[:,np.argmin(abs(axes[1])),:]==2
        arrays[f"{name}/electron_xz"]=np.sum(pe*reader.weights(axes[1])[None,:,None],axis=1)
        print(name, f"{wavelength:.2f} nm, e barrier {delta*1000:.1f} meV, "
              f"QD e={e['weight_QD']:.3f}, WL h={transitions[0]['h']['weight_WL']:.3f}")
    results={name:results[name] for name in manifest["cases"]}
    vis=OUT/"visualize";vis.mkdir(exist_ok=True)
    fig,axs=plt.subplots(2,len(results),sharex=True,sharey=True,figsize=(8.5,6),layout="constrained")
    for row,key in enumerate(("electron_xz","hole_xz")):
        vmax=max(arrays[f"{n}/{key}"].max() for n in results)
        for col,(name,r) in enumerate(results.items()):
            ax=axs[row,col]
            x=arrays[f"{name}/x_nm"]; z=arrays[f"{name}/z_nm"]
            im=ax.pcolormesh(x,z,arrays[f"{name}/{key}"],shading="auto",vmin=0,vmax=vmax,cmap="magma")
            ax.contour(x,z,arrays[f"{name}/QD_xz"],levels=[.5],colors="white",linewidths=.8)
            ax.contour(x,z,arrays[f"{name}/WL_xz"],levels=[.5],colors="cyan",linewidths=.65)
            if row==0: ax.set_title(f"{name.split('_')[-1][:-4]} | {r['wavelength_nm']:.1f} nm")
            if row==1: ax.set_xlabel("x (nm)")
        axs[row,0].set_ylabel(("Electron" if row==0 else "Hole")+" | z (nm)")
        fig.colorbar(im,ax=axs[row,:],label="Projected probability (nm$^{-2}$)",shrink=.83)
    fig.savefig(vis/"01_localization.png",dpi=155)
    np.savez_compressed(OUT/"plot_data.npz",**arrays)
    (OUT/"levels.json").write_text(json.dumps(results,indent=2,ensure_ascii=False,allow_nan=False)+"\n")
if __name__=="__main__":
    main()
