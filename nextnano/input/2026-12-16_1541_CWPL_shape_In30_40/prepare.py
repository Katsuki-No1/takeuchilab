"""Create matched 25 K trial geometries. TEM dimensions refer to full height in this series."""
from pathlib import Path
from copy import deepcopy
import sys, csv, json, re, hashlib
from runpy import run_path
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
OUT=ROOT/"nextnano/output"/HERE.name
REF=HERE.parent/"2026-11-03_III-N_material_params"
OLD=HERE.parent/"2026-12-16_1541_QD_In30_40"
PREV=OUT.parent/OLD.name
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,b):
    if type(b)==str: b=b.encode()
    if p.exists():
        assert p.read_bytes()==b,p
    else:
        p.write_bytes(b)
def parent(c):
    return f"1541_QD{c}_WL10.25K"

def verify(src):
    allowed={"baseline_reference","requires_conversion","baseline_requires_energy_reference_mapping"}
    rows=list(csv.DictReader((REF/"params.csv").open(encoding="utf-8-sig")))
    assert len(rows)==135
    ids=sorted(r["record_id"] for r in rows if r["usage_status"] in allowed)
    assert all(case["record_ids"]==ids for case in src["cases"].values())
    assert sha(REF/"params.csv")==sha(OLD/"params_snapshot.csv")==src["params_sha256"]
    assert sha(OLD/"bulk.nnp")==sha(PREV/"bulk/bulk.nnp")==src["bulk"]["sha256"]
    for a,b in [("params.csv","params_snapshot.csv"),("README.md","material_reference.md")]:
        write(HERE/b,(REF/a).read_bytes())
    write(HERE/"run.ps1",(OLD/"run.ps1").read_bytes())
    verify_fn=run_path(str(PREV.parent/"2026-12-06_1541_QD_In_sensitivity/analyze.py"))["verified_qd_values"]
    bands=np.loadtxt(PREV/"bulk/bias_00000/bandedges.dat",skiprows=1)
    mats={k:v for case in src["cases"].values() for k,v in case["materials"].items()}
    result={}
    for j,key in enumerate(src["bulk"]["order"]):
        v=mats[key]
        verify_fn(PREV/"bulk",key,v,25)
        b=bands[(bands[:,0]>j*8+.5)&(bands[:,0]<(j+1)*8-.5)]
        vb=b[:,2:5].max(axis=1)
        assert len(b)>0
        np.testing.assert_allclose(vb,v["Evmax"],rtol=0,atol=1e-7)
        np.testing.assert_allclose(b[:,1]-vb,v["gap_at_T"],rtol=0,atol=1e-7)
        result[key]=[float(vb[0]),float(b[0,1]-vb[0])]
    write(OUT/"bulk_verified.json",json.dumps(dict(source=str(PREV.relative_to(ROOT)/"bulk"),
          bands_sha256=sha(PREV/"bulk/bias_00000/bandedges.dat"),VBM_Eg_eV=result),indent=2)+"\n")

def lattice(g):
    a,p,w,h=(g[k] for k in ("AlGaN_nm","pitch_nm","WL_nm","h_nm"))
    planes=[(-8.,.9)]
    for i in range(4):
        z=i*p
        planes.extend([(z,.45),(z+a,.32)])
        if i==3:
            planes.append((z+a+4.13,.90))
            break
        planes.extend((z+a+w*k/5,.32) for k in range(1,6))
        top=z+a+w+h
        if g["geometry_kind"].startswith("fixed D"):
            # Map the 6 actual z intervals of the row-34 reference to the trial height.
            dep=OUT/"Q30_r34/bias_00000/Quantum/active/Gamma/probability_k00000_0001.fld"
            with np.load(OUT/"plot_data.npz") as arrays:
                raw=arrays["Q30_r34/z"]
            pos=raw-p-a-w
            frac=pos[(pos>1e-3)&(pos<2.263-1e-3)]/2.263
            assert len(frac)==5
            planes.extend((z+a+w+h*ratio,.42) for ratio in frac)
            g["grid_source_sha256"]=sha(dep)
        # Keep the WL planes; resolve each apex and GaN gap with ~0.4 nm intervals.
        gap=(i+1)*p-top
        assert gap>0
        n=max(3,round(gap/.4))
        planes.extend((top+gap*k/n,.42) for k in range(n))
    assert all(t[0]>s[0] for s,t in zip(planes,planes[1:]))
    return "".join(f"        line {{ pos = {z:.10f} spacing = {dx:g} }}\n" for z,dx in planes)

def create(src,manifest,c,key,D,total,kind,lines,fraction=None):
    name=f"Q{c}_{key}"
    if name in manifest["cases"]:
        assert manifest["cases"][name]["geometry"]["D_nm"]==D
        assert manifest["cases"][name]["geometry"]["h_nm"]==total-1
        assert sha(HERE/(name+".nnp"))==manifest["cases"][name]["sha256"]
        return
    old=parent(c)
    case=deepcopy(src["cases"][old])
    ref=OLD/(old+".nnp")
    assert sha(ref)==case["sha256"]
    g=case["geometry"]
    old_h=g["h_nm"]
    g.pop("chosen_TEM_row")
    g.update(D_nm=D,h_nm=total-g["WL_nm"],height_including_WL_nm=total,
             geometry_kind=kind,source_lines=lines,shape_fraction=fraction)
    assert 0<g["h_nm"]<g["GaN_nm"] and D<2*20.5 and .1<g["QD_x"]==c/100
    case.update(parent_file=str(ref.relative_to(ROOT)),parent_input_sha256=sha(ref),
                control="QD In fixed, TEM total height minus 1 nm WL, nominal pitch unchanged.")
    template=ref.read_text()
    data=re.sub(r"(?<=    zgrid \{\n).*?(?=    \}\n\}\nclassical)",lattice(g),template,flags=re.S)
    radius=D/2
    assert data.count("[-10.843,10.843]")==6
    data=data.replace("[-10.843,10.843]",f"[{-radius:.10f},{radius:.10f}]")
    for i in range(3):
        base=i*g["pitch_nm"]+g["AlGaN_nm"]+g["WL_nm"]
        oldtop=f"top = [0,0,{base+old_h:.10f}]"
        assert data.count(oldtop)==1
        data=data.replace(oldtop,f'top = [0,0,{base+g["h_nm"]:.10f}]')
    assert template.split("classical {")[1]==data.split("classical {")[1]
    path=HERE/(name+".nnp")
    write(path,f"# {name} total = {total:.6f} nm incl. WL, D = {D:.6f} nm\n"+data.split("\n",1)[1])
    case["sha256"]=sha(path)
    manifest["cases"][name]=case
    print(name,D,g["h_nm"],kind)

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    src=json.loads((OLD/"variants.json").read_text())
    verify(src)
    tem=ROOT/src["TEM_path"]
    assert sha(tem)==src["TEM_sha256"]
    group=""
    rows={}
    for line,r in enumerate(csv.reader(tem.open(encoding="utf-8-sig")),1):
        if not r[1].startswith("QD_"): continue
        if r[-1]:group=r[-1]
        rows[line]=dict(line=line,label=r[1],image=r[2],group=group,D=float(r[9]),H=float(r[10]))
    assert len(rows)==39 and min(rows,key=lambda l:rows[l]["H"])==34
    file=HERE/"variants.json"
    if file.exists():
        manifest=json.loads(file.read_text())
    else:
        manifest={k:src[k] for k in ["sample_id","params_sha256","TEM_path","TEM_sha256","density","conversion_rules"]}
        manifest.update(parent_manifest=str((OLD/"variants.json").relative_to(ROOT)),parent_sha256=sha(OLD/"variants.json"),
                        bulk_source=src["bulk"],TEM_rows=list(rows.values()),cases={})
    assert manifest["parent_sha256"]==sha(OLD/"variants.json")
    for spec in sys.argv[1:]:
        c,key=spec.split("_")
        c=int(c[1:])
        if key.startswith("r"):
            line=int(key[1:])
            t=rows[line]
            create(src,manifest,c,key,t["D"],t["H"],"TEM pair, measured H assumed total",[line])
        elif key.startswith("t"):
            t=int(key[1:])/10000
            assert 0<=t<=1
            D,H=((1-t)*rows[34][k]+t*rows[6][k] for k in ["D","H"])
            create(src,manifest,c,key,D,H,"interpolation on TEM pair segment",[34,6],t)
        elif key.startswith("h"):
            h=int(key[1:])/1000
            assert 0.8<=h<=3.0
            create(src,manifest,c,key,rows[34]["D"],h+1,
                   "fixed D from 34, numerical height diagnostic",[34])
        else:
            raise ValueError(key)
    file.write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n")
if __name__=="__main__": main()
