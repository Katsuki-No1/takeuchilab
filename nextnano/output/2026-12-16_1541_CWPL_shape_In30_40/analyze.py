"""Reuse the same single-particle selection and direct interaction as for the three references."""
from pathlib import Path
from runpy import run_path
from hashlib import sha256
import json,sys
import numpy as np

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[2]
IN=ROOT/"nextnano/input"/OUT.name
PREV=OUT.parent/"2026-12-16_1541_QD_In30_40"
source=PREV/"extract.py"
lib=run_path(str(source))
spec=json.loads((IN/"variants.json").read_text())
def sha(p):
    return sha256(p.read_bytes()).hexdigest()

def history():
    rows=[]
    for folder in ("2026-12-06_1541_CWPL_In_fit","2026-12-06_1541_WL_less_than_QD","2026-12-12_1541_density_check"):
        d=OUT.parent/folder
        inputs=IN.parent/folder
        manifest=json.loads((inputs/"variants.json").read_text())
        if folder.endswith("_check"):
            results=[json.loads((d/"levels.json").read_text())["1541_Al10_zFine.25K"]]
        else:
            results=json.loads((d/"comparison.json").read_text())["trials"]
        for x in results:
            name=x["case"]
            f=inputs/(name+".nnp")
            item=manifest["cases"][name]
            assert sha(f)==item["sha256"]
            geom=item["geometry"]
            e=x.get("photon_eV",x.get("corrected_eV"))
            rows.append(dict(case=name,src=str(f.relative_to(ROOT)),sha256=sha(f),photon_eV=e,wavelength_nm=lib["HC"]/e,
                        **{k:geom[k] for k in ("D_nm","h_nm","WL_x","QD_x","WL_nm","pitch_nm","lateral_period_nm")}))
    return rows

def interaction(axes,pe,ph,material_eps,step):
    """Same frozen-state quadrature, but correlate first to avoid a 3N kernel FFT."""
    from scipy.fft import rfftn,irfftn,next_fast_len
    from scipy.interpolate import RegularGridInterpolator
    regular=[np.linspace(g[0],g[-1],round((g[-1]-g[0])/step)+1) for g in axes[::-1]]
    zz,yy,xx=regular
    Y,X=np.meshgrid(yy,xx,indexing="ij")
    size=tuple(next_fast_len(2*len(g)-1,real=True) for g in regular)
    spacing=[g[1]-g[0] for g in regular]
    def ft(p):
        f=RegularGridInterpolator(axes[::-1],p)
        weights=np.empty((len(zz),len(yy),len(xx)))
        for i,z in enumerate(zz):
            weights[i]=np.maximum(f((np.full_like(Y,z),Y,X)),0)
        weights/=weights.sum()
        return rfftn(weights,s=size,workers=1)
    a=ft(pe)
    b=ft(ph)
    np.conjugate(b,out=b)
    a*=b
    del b
    corr=irfftn(a,s=size,overwrite_x=True,workers=1)
    del a
    # Each signed separation is represented without wrap-around.
    directions=[np.minimum(np.arange(n),n-np.arange(n))*d for d,n in zip(spacing,size)]
    yx2=directions[1][:,None]**2+directions[2][None,:]**2
    offsets=(np.arange(12)+.5)/12-.5
    z0,y0,x0=np.meshgrid(*(d*offsets for d in spacing),indexing="ij")
    equiv=1/np.mean(1/np.sqrt(z0**2+y0**2+x0**2))
    energy=0.
    for i,z in enumerate(directions[0]):
        r=np.sqrt(yx2+z*z)
        if i==0:r[0,0]=equiv
        energy+=np.sum(corr[i]/r)
    return float(1.43996455/material_eps*energy)

def validate_quadrature():
    source_data=json.loads((PREV/"summary.json").read_text())["results"][0]
    reader=lib["READER"]
    g=json.loads((IN.parent/PREV.name/"variants.json").read_text())["cases"][source_data["case"]]["geometry"]
    q=PREV/source_data["case"]/"bias_00000/Quantum/active"
    axes,_,_,pe,_=reader.get_state(q/"Gamma",1,g)
    _,_,_,ph,_=reader.get_state(q/"kp6",1,g)
    for step,ref in [(.30,source_data["coarse_J1_eV"]),(.22,source_data["direct_eV"])]:
        trial=interaction(axes,pe,ph,source_data["epsilon"],step)
        print("equivalent FFT quadrature",step,trial,ref,abs(trial-ref),flush=True)
        assert abs(trial-ref)<1e-10

def run():
    target=lib["cwpl"]()
    target["eV_from_peak_nm"]=lib["HC"]/target["peak_nm"]
    old=json.loads((PREV/"summary.json").read_text())
    assert old["cwpl"]["source"]==target["source"]
    assert sha(IN/"params_snapshot.csv")==spec["params_sha256"]
    for f,h in old["dependencies_sha256"].items():
        assert sha(ROOT/f)==h
    get=lib["calculate"]
    get.__globals__.update(OUT=OUT,IN=IN,SPEC=spec)
    get.__globals__["LIB"]["frozen_coulomb"]=interaction
    if "--check" in sys.argv:
        validate_quadrature()
    fn=OUT/"summary.json"
    npz=OUT/"plot_data.npz"
    records={}
    arrays={}
    if fn.exists():
        past=json.loads(fn.read_text())
        assert past["dependencies"][str(source.relative_to(ROOT))]==sha(source)
        records=past["runs"]
        with np.load(npz) as a:
            arrays={k:a[k] for k in a.files}
    for r in old["results"]:
        assert sha(ROOT/spec["cases"]["Q%d_r34"%r["In_percent"]]["parent_file"])==r["input_sha256"]
        r["geometry"]=dict(D_nm=21.686,h_nm=4.805,height_including_WL_nm=5.805,source_lines=[6],
                           geometry_kind="prior, TEM height taken as protrusion")
    def save():
        paths=[source,Path(__file__),IN/"variants.json",IN/"params_snapshot.csv",OUT/"bulk_verified.json",IN/"prepare.py",PREV/"summary.json"]
        m=dict(cwpl=target,earlier_calibrations=history(),prior=old["results"],runs=records,
              selection=old["conditions"],Kane_eV=old["Kane_eV"],dependency_chain=old["dependencies_sha256"],
              dependencies={str(f.relative_to(ROOT)):sha(f) for f in paths},
              all_inputs_accounted_for=set(spec["cases"])==set(records))
        np.savez_compressed(npz,**arrays)
        fn.write_text(json.dumps(m,indent=2,ensure_ascii=False,allow_nan=False)+"\n")
    for key,c in spec["cases"].items():
        if key in records:
            assert records[key]["input_sha256"]==c["sha256"]==sha(IN/(key+".nnp"))
            continue
        path=OUT/key
        if not (path/"copy_complete.txt").exists():
            continue
        g=c["geometry"]
        r,values=get(key,c,target)
        r["geometry"]=g
        r["delta_nm"]=r["wavelength_nm"]-target["peak_nm"]
        r["delta_vs_nm_meV"]=(r["photon_eV"]-target["eV_from_peak_nm"])*1000
        r["GaN_gap_nm"]=g["GaN_nm"]-g["h_nm"]
        labels=values["cell_ids"]
        z=values["z"]
        dz=np.diff(z)
        ix=np.argmin(abs((values["x"][1:]+values["x"][:-1])/2))
        r["central_mesh_height_nm"]=float(dz[labels[:,ix]==3].sum())
        r["central_cells_QD_WL"]=[int(np.sum(labels[:,ix]==i)) for i in (3,2)]
        assert abs(r["central_mesh_height_nm"]-g["h_nm"])<.001
        assert abs(sum(dz[labels[:,ix]==2])-1.)<.001
        assert set(np.unique(labels))=={0,1,2,3}
        for carrier in ("electron","hole1"):
            assert abs(dz@values[carrier+"_xz"]@np.diff(values["x"])-1)<1e-7
        print(key,"photon eV, nm, delta nm, delta meV, h1 QD, M2, gap, cells",*[r[k] for k in ["photon_eV","wavelength_nm","delta_nm","delta_vs_nm_meV"]],
              r["candidates"][0]["hole"]["fraction"]["QD"],r["mean_inplane_M2"],r["GaN_gap_nm"],r["central_cells_QD_WL"],flush=True)
        records[key]=r
        arrays.update({key+"/"+k:v for k,v in values.items()})
        save()
    save()
    print("Completed",list(records),"pending",sorted(set(spec["cases"])-set(records)),flush=True)
    if "--final" in sys.argv:
        assert set(spec["cases"])==set(records)
if __name__=="__main__":run()
