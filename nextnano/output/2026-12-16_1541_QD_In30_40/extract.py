"""Audit matched nextnano++ cases and extract ground-state optical candidates."""
from pathlib import Path
from runpy import run_path
import argparse
import hashlib
import json

import numpy as np
from openpyxl import load_workbook

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
IN = ROOT / "nextnano/input" / OUT.name
SPEC = json.loads((IN/"variants.json").read_text())
LIB = run_path(str(OUT.parent/"2026-12-06_1541_QD_In_sensitivity/analyze.py"))
READER = LIB["reader"]
REFERENCE = run_path(str(ROOT/"scripts/compare_1541_al_directional.py"))["confined_reference"]
WL = "WL_In10"
HC = 1239.841984

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def cwpl():
    prior = OUT.parent/"2026-12-06_1541_WL_less_than_QD/comparison.json"
    record = json.loads(prior.read_text())
    meta = record["source"]
    workbook = ROOT/meta["file"]
    assert sha(workbook) == meta["sha256"]
    book = load_workbook(workbook, read_only=True, data_only=True)
    row = [c.value for c in book[meta["sheet"]][17][:5]]
    book.close()
    assert all(v in row for v in [25, 514.8, 2.408])
    return dict(source=meta, row=17, temperature_K=25, peak_eV=2.408, peak_nm=514.8)

def material_grid(axes, centers, names):
    idx = []
    for axis, mid in zip(axes, centers):
        projected = .5*(axis[:-1]+axis[1:])
        use = np.argmin(abs(projected[:,None]-mid[None,:]),axis=1)
        assert np.all(np.diff(use)==1)
        np.testing.assert_allclose(mid[use],projected,atol=3e-4,rtol=0)
        idx.append(use)
    return names[np.ix_(*idx[::-1])]

def integrate(prob, axes, cells, label_qd, radius, saved, prefix):
    # Eight corners averaged per finite volume. Dimension order is z, y, x.
    ave = prob
    for dim in range(3):
        a = np.moveaxis(ave, dim, 0)
        ave = np.moveaxis((a[1:]+a[:-1])/2, 0, dim)
    x,y,z = axes
    xc,yc,zc = [.5*(v[1:]+v[:-1]) for v in axes]
    mass = ave*np.diff(z)[:,None,None]*np.diff(y)[None,:,None]*np.diff(x)[None,None,:]
    norm = float(mass.sum())
    assert abs(norm-1)<3e-7
    mass /= norm
    fractions = {k:float(mass[cells==v].sum()) for k,v in
                 [("GaN","GaN"),("WL",WL),("QD",label_qd),("AlGaN","Barrier_Al10")]}
    assert abs(sum(fractions.values())-1)<3e-7
    under = np.hypot(yc[:,None],xc[None,:])<=radius
    footprint = float(mass[(cells==WL)&under[None,:,:]].sum())
    saved[prefix+"_xz"] = mass.sum(axis=1)/(np.diff(z)[:,None]*np.diff(x)[None,:])
    saved[prefix+"_z"] = mass.sum(axis=(1,2))/np.diff(z)
    return dict(norm=norm,fraction=fractions,WL_under=footprint,
                WL_outside=fractions["WL"]-footprint, zmean_nm=float(mass.sum(axis=(1,2))@zc))

def local_wl(grid, names, ec, g, mat, electron_E, saved):
    x,y,z = grid
    iy = int(np.argmin(abs(y)))
    bottom = g["pitch_nm"]+g["AlGaN_nm"]
    top = bottom+g["WL_nm"]
    tests=[]
    for distance in (18.5,20.,21.5):
        ix = int(np.argmin(abs(x-distance)))
        for margin in (2.5,3.5):
            use = (z>=bottom-margin)&(z<=top+margin)
            labels=names[use,iy,ix]
            assert not np.any(np.char.startswith(labels,"QD_"))
            mass = np.array([mat[m]["me_parallel"] for m in labels])
            potential=ec[use,iy,ix]
            levels,weight,density=REFERENCE(z[use],potential,mass,labels==WL)
            shoulder=float(potential[z[use]<bottom].max())
            eligible = np.flatnonzero((weight>=.5)&(levels<shoulder))
            chosen = int(eligible[0]) if len(eligible) else None
            primary = distance==20 and margin==3.5
            if primary:
                saved["cut_z"]=z[use]
                saved["cut_Ec"]=potential
                saved["cut_WL"]=labels==WL
                saved["cut_density"]=density.T
            tests.append(dict(x_requested=distance,x_nm=x[ix],y_nm=y[iy],margin_nm=margin,
                              z_nm=z[use].tolist(),potential_eV=potential.tolist(),mass_m0=mass.tolist(),
                              labels=labels.tolist(),WL_weight=weight.tolist(),E_eV=levels.tolist(),
                              primary=primary,lower_shoulder_eV=shoulder,selected_index0=chosen,
                              offset_meV=None if chosen is None else 1e3*(levels[chosen]-electron_E)))
    return tests

def calculate(name, case, target):
    path=OUT/name
    log=(OUT/(name+".log")).read_text(encoding="utf-8-sig")
    assert log.startswith("Exit code: 0") and "DONE." in log and "nextnano++ 2.4.27" in log
    assert "successfully" in (path/"job_done.txt").read_text().lower()
    assert log.count("-direction:  periodic")==3
    assert sha(IN/(name+".nnp"))==sha(path/(name+".nnp"))==case["sha256"]
    g=case["geometry"]
    mat={k:LIB["verified_qd_values"](path,k,v,25) for k,v in case["materials"].items()}
    qd,=[k for k in mat if k.startswith("QD_")]
    q=path/"bias_00000/Quantum/active"
    energies=READER.table(q/"Gamma/energy_spectrum_k00000.dat")
    valence=READER.table(q/"kp6/energy_spectrum_k00000.dat")
    transitions=READER.table(q/"Gamma_kp6/transition_energies_k00000.txt")
    assert len(energies)==4 and len(valence)==8
    assert transitions.shape==(32,3)
    for i,ei in energies:
        for j,ej in valence:
            native=transitions[(transitions[:,0]==i)&(transitions[:,1]==j),2]
            assert len(native)==1
            np.testing.assert_allclose(native[0],ei-ej,atol=7e-6,rtol=0)
    assert np.all(np.diff(energies[:,1])>=-1e-7) and np.all(np.diff(valence[:,1])<=1e-7)
    centers,names,ec,ev=READER.device(path)
    axes,vol,_,pe,e=READER.get_state(q/"Gamma",1,g)
    cells=material_grid(axes,centers,names)
    x,y,z=axes
    on_y=np.argmin(abs((y[:-1]+y[1:])/2))
    saved=dict(x=x,z=z,cell_ids=np.array([["GaN","Barrier_Al10",WL,qd].index(n)
                                           for n in cells[:,on_y,:].ravel()]).reshape(cells[:,on_y,:].shape))
    a,b,c=centers
    ix,iy=np.argmin(abs(a)),np.argmin(abs(b))
    p=g["pitch_nm"]
    wl0=p+g["AlGaN_nm"]
    apex=wl0+g["WL_nm"]+g["h_nm"]
    on_axis=names[:,iy,ix]
    assert np.count_nonzero((c>apex)&(c<2*p)&(on_axis=="GaN"))>=2
    assert np.count_nonzero((c>wl0)&(c<wl0+g["WL_nm"])&(on_axis==WL))>=5
    np.testing.assert_allclose(np.ptp(READER.table(path/"grid_x.dat")[:,0]),46.)
    saved.update(z_axis=c,Ec_axis=ec[:,iy,ix],Ev_axis=ev[:,iy,ix])
    electron=integrate(pe,axes,cells,qd,g["D_nm"]/2,saved,"electron")
    electron_E=energies[0,1]
    tests=local_wl(centers,names,ec,g,mat,electron_E,saved)
    primary=next(t for t in tests if t["primary"])
    eps=(mat[WL]["epsilon_perpendicular"]**2*mat[WL]["epsilon_parallel"])**(1/3)
    candidates=[]
    for state,energy in valence:
        j=int(state)
        if valence[0,1]-energy>.001+1e-9:
            continue
        ax,_,_,ph,h=READER.get_state(q/"kp6",j,g)
        for u,v in zip(ax,axes):
            np.testing.assert_array_equal(u,v)
        hole=integrate(ph,axes,cells,qd,g["D_nm"]/2,saved,f"hole{j}")
        raw=electron_E-energy
        official=transitions[(transitions[:,0]==1)&(transitions[:,1]==j),2]
        assert len(official)==1
        np.testing.assert_allclose(official,raw,atol=7e-6)
        optical=READER.transition(q,dict(e,energy_eV=electron_E),dict(h,energy_eV=energy),g)
        if j==1:
            first=ph
            coarse=LIB["frozen_coulomb"](axes,pe,ph,eps,.30)
            first_J=LIB["frozen_coulomb"](axes,pe,ph,eps,.22)
        reuse=j!=1 and np.sum(abs(ph-first)*vol)<1e-5
        J=first_J if j==1 or reuse else LIB["frozen_coulomb"](axes,pe,ph,eps,.22)
        candidates.append(dict(state=j,hole=hole,single_eV=raw,coulomb_eV=J,
                           same_as_first=bool(reuse),corrected_eV=raw-J,
                           M2=optical["in_plane_mean_abs_M2_eV2_nm2"]))
    weights=[c["M2"] for c in candidates]
    assert sum(weights)>0
    def mean(k):
        return float(np.average([c[k] for c in candidates],weights=weights))
    photon=mean("corrected_eV")
    charges=(path/"bias_00000/total_charges.txt").read_text().splitlines()[:2]
    files=[path/"Structure/materials.fld",path/"bias_00000/bandedges.fld",
           q/"Gamma/probability_k00000_0001.fld",q/"kp6/probability_k00000_0001.fld",
           q/"Gamma_kp6/transition_energies_k00000.txt",path/"simulation_database.txt",OUT/(name+".log")]
    result=dict(case=name,In_percent=round(g["QD_x"]*100),input_sha256=case["sha256"],
                source_sha256={str(f.relative_to(ROOT)):sha(f) for f in files},
                material_echo=mat,axis_xy_nm=[a[ix],b[iy]],classical_charges=charges,
                electron=electron,eigen_e_eV=energies.tolist(),eigen_v_eV=valence.tolist(),
                native_transitions_eV=transitions.tolist(),
                raw_eV=mean("single_eV"),direct_eV=mean("coulomb_eV"),epsilon=eps,
                coarse_J1_eV=coarse,candidates=candidates,mean_inplane_M2=float(np.mean(weights)),
                photon_eV=photon,wavelength_nm=HC/photon,delta_meV=(photon-target["peak_eV"])*1000,
                z_separation_nm=electron["zmean_nm"]-candidates[0]["hole"]["zmean_nm"],
                WL_offset_meV=primary["offset_meV"],wl_tests=tests)
    return result,saved

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--partial",action="store_true",help="Inspect completed cases without publishing a partial series")
    args=parser.parse_args()
    assert sha(IN/"params_snapshot.csv")==SPEC["params_sha256"]
    target=cwpl()
    records=[]
    arrays={}
    for name,case in SPEC["cases"].items():
        if not (OUT/name/"copy_complete.txt").exists():
            if not args.partial:
                raise RuntimeError("Still missing "+name)
            continue
        row,values=calculate(name,case,target)
        print(name, "eV, nm, delta meV, electron WL offset meV",row["photon_eV"],
              row["wavelength_nm"],row["delta_meV"],row["WL_offset_meV"])
        print("h1",row["candidates"][0]["hole"],"e1",row["electron"]["fraction"])
        print("classical",row["classical_charges"])
        print("WL checks",[(t["offset_meV"],max(t["WL_weight"])) for t in row["wl_tests"]])
        if records:
            for key in ("x","z","z_axis","cell_ids"):
                np.testing.assert_array_equal(arrays[records[0]["case"]+"/"+key],values[key])
        records.append(row)
        arrays.update({name+"/"+k:v for k,v in values.items()})
    if args.partial:
        return
    inputs=[IN/"variants.json",IN/"params_snapshot.csv",OUT/"bulk_verified.json",
            Path(__file__),Path(READER.__file__),ROOT/"scripts/compare_1541_al_directional.py",
            OUT.parent/"2026-12-05_InGaN_PLE_optical_edges/compare_ple.py",
            OUT.parent/"2026-12-06_1541_QD_In_sensitivity/analyze.py"]
    summary=dict(cwpl=target,results=records,Kane_eV=READER.KANE_E,
                 conditions=dict(temperature_K=25,inplane_M2_window_meV=1,mesh_coulomb_nm=[.22,.30],
                                 class_ids=["GaN","AlGaN","WL","QD"],WL_min_weight=.5),
                 dependencies_sha256={str(f.relative_to(ROOT)):sha(f) for f in inputs})
    (OUT/"summary.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False,allow_nan=False)+"\n")
    np.savez_compressed(OUT/"plot_data.npz",**arrays)

if __name__=="__main__":
    main()
