"""Verify new runs and separate the nearest simulated point from an interpolated root."""
from pathlib import Path
import json
from hashlib import sha256
import numpy as np
out=Path(__file__).resolve().parent
root=out.parents[2]
source=root/"nextnano/input"/out.name
summary=json.loads((out/"summary.json").read_text())
spec=json.loads((source/"variants.json").read_text())
arrays=np.load(out/"plot_data.npz")
rows=summary["runs"]
H0=min(row["H"] for row in spec["TEM_rows"])
E=summary["cwpl"]["eV_from_peak_nm"]

def digest(p):
    return sha256(p.read_bytes()).hexdigest()

def allchecks():
    assert summary["all_inputs_accounted_for"]
    assert set(rows)==set(spec["cases"])
    for f,h in {**summary["dependency_chain"],**summary["dependencies"]}.items():
        assert digest(root/f)==h
    for name,r in rows.items():
        case=spec["cases"][name]
        g=case["geometry"]
        parent=root/case["parent_file"]
        assert digest(parent)==case["parent_input_sha256"]
        f=source/(name+".nnp")
        assert digest(f)==digest(out/name/f.name)==case["sha256"]
        for p,sha in r["source_sha256"].items():assert digest(root/p)==sha
        assert f.read_text().split("classical {",1)[1]==parent.read_text().split("classical {",1)[1]
        assert f.read_text().split("global {",1)[1].split("structure {")[0]==parent.read_text().split("global {",1)[1].split("structure {")[0]
        assert g["WL_nm"]==1 and g["WL_x"]==.10 and g["AlGaN_x"]==.10
        assert abs(g["QD_x"]-r["In_percent"]/100)<1e-7
        assert abs(g["pitch_nm"]-g["AlGaN_nm"]-g["WL_nm"]-g["h_nm"]-r["GaN_gap_nm"])<1e-9
        assert len(r["native_transitions_eV"])==32
        assert np.isclose(r["raw_eV"]-r["direct_eV"],r["photon_eV"],rtol=0,atol=1e-10)
        assert r["mean_inplane_M2"]>0
        z=arrays[name+"/z"]
        for carrier in ["electron","hole1"]:
            assert abs(np.diff(z)@arrays[name+"/"+carrier+"_xz"]@np.diff(arrays[name+"/x"])-1)<1e-7
        if "_r6" not in name:
            frac=(z-g["pitch_nm"]-g["AlGaN_nm"]-g["WL_nm"])/g["h_nm"]
            rel=frac[(frac>=-1e-4)&(frac<1.0001)]
            z0=arrays["Q30_r34/z"]
            t=(z0-g["pitch_nm"]-g["AlGaN_nm"]-g["WL_nm"])/2.263
            np.testing.assert_allclose(rel,t[(t>=-1e-4)&(t<1.0001)],atol=1e-7)
    print("Inputs, material blocks, common geometry, normalizations, transitions OK",len(rows))

def fit(c):
    trials=[r for name,r in rows.items() if name.startswith(f"Q{c}_h") or name==f"Q{c}_r34"]
    assert all(r["geometry"]["D_nm"]==16.619 for r in trials)
    ordered=sorted(trials,key=lambda r:r["geometry"]["h_nm"])
    h=np.array([r["geometry"]["h_nm"] for r in ordered])
    e=np.array([r["photon_eV"] for r in ordered])
    assert np.all(np.diff(e)<0)
    best=min(trials,key=lambda r:abs(r["delta_nm"]))
    pair=np.flatnonzero((e[:-1]>=E)&(e[1:]<=E))
    if len(pair):
        j=int(pair[0])
        interpolated=float(h[j]+(E-e[j])*(h[j+1]-h[j])/(e[j+1]-e[j]))
        bounding=[ordered[j]["case"],ordered[j+1]["case"]]
    else:
        interpolated=bounding=None
    chosen=best["geometry"]["height_including_WL_nm"]
    return dict(nearest_run=best["case"],height_nm=chosen,protrusion_nm=chosen-1.,
                predicted_nm=best["wavelength_nm"],difference_nm=best["delta_nm"],
                difference_meV=best["delta_vs_nm_meV"],height_vs_TEM_minimum_nm=chosen-H0,
                interpolated_protrusion_nm=interpolated,interpolation_pair=bounding,
                tested_in_height_order=[r["case"] for r in ordered])

if __name__=="__main__":
    allchecks()
    result={str(c):fit(c) for c in (30,35,40)}
    for c,r in result.items():print(c,r)
    summary["calibration"]=dict(target_nm=summary["cwpl"]["peak_nm"],D_nm=16.619,WL_nm=1,
       trials=result,notes="Linear interpolation in energy only between bracketing points. Values at intermediate heights are estimates, not solver outputs.")
    summary["dependencies"][str(Path(__file__).resolve().relative_to(root))]=digest(Path(__file__).resolve())
    (out/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
