"""Prepare matched 25 K nextnano++ control cases for 1541. No composition fitting."""
from pathlib import Path
import csv, hashlib, re, json, statistics, copy, math
from zipfile import ZipFile
import xml.etree.ElementTree as ET

I=Path(__file__).resolve().parent
P=I.parent/"2026-12-11_1541_TEM_transfer"
ROOT=I.parents[2]
base="1541_Al10_anchor.25K"
sha=lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
def save(path,data):
    if isinstance(data,str): data=data.encode("utf8")
    if path.exists() and path.read_bytes()!=data:
        raise ValueError("Existing file differs: "+str(path))
    if not path.exists(): path.write_bytes(data)
def dump(path,obj):save(path,json.dumps(obj,ensure_ascii=False,indent=2)+"\n")
def main():
    m=json.loads((P/"variants.json").read_text())
    c=m["cases"][base]
    g=c["geometry"]
    mat=I.parent/"2026-11-03_III-N_material_params"/"params.csv"
    assert sha(mat)==m["params_sha256"]==sha(P/"params_snapshot.csv")
    rows={a["record_id"]:a for a in csv.DictReader(mat.open(encoding="utf-8-sig"))}
    assert len(c["record_ids"])==110 and all(rows[k]["usage_status"] in {
        "baseline_reference","requires_conversion","baseline_requires_energy_reference_mapping"} for k in c["record_ids"])
    assert sha(P/(base+".nnp"))==c["sha256"]
    assert sha(ROOT/m["TEM_path"])==m["TEM_sha256"]
    assert sha(ROOT/g["Al_EDS_table"])==g["Al_EDS_sha256"]
    al=json.loads((ROOT/g["Al_EDS_table"]).read_text())["samples"][0]
    assert str(al["settings"]["sample"])=="1541" and sha(Path(al["source"]))==al["source_sha256"]
    pitch=statistics.median(al["summary"]["interband_center_spacing_nm"])
    slides=Path("/mnt/c/Users/clann/Documents/takeuchi_lab/学会/学会data/InGaNQD(2025)/Growth conditions of InGaN QDs samples .pptx")
    with ZipFile(slides) as z:
        s3="".join(e.text or "" for e in ET.fromstring(z.read("ppt/slides/slide3.xml")).iter() if e.tag.endswith("}t"))
        assert "over3.0×1010cm-2" in "".join(s3.split())
    sheet=Path("/mnt/c/Users/clann/OneDrive/sample_structureA-C.pdf")
    density={"sample":"1541","quantity":"areal dot density, per active layer","unit":"cm^-2",
            "operator":">","lower_bound":3.0e10,"dots_per_layer_cell":1,"square_cell":True,
            "L_exclusive_upper_nm":math.sqrt(1e14/3e10),"default_lateral_period_nm":46.,
            "default_equivalent_cm-2":1e14/46**2,"sample_measured_value":None,
            "source":"user instruction 2026-12-12 and growth information slide 3, series-level bound",
            "growth_slides":str(slides),"growth_slides_sha256":sha(slides),"structure_pdf":str(sheet),
            "structure_pdf_sha256":sha(sheet),
            "note":"46 nm retained for traceability only. 57.5 nm is a grid-matched near-bound sensitivity. Do not infer a pair distance, volume density or carrier density."}
    dump(I/"density.json",density)
    save(I/"params_snapshot.csv",mat.read_bytes())
    save(I/"material_reference.md",(P/"material_reference.md").read_bytes())
    src=(P/(base+".nnp")).read_text()
    m.update(cases={},reference_input=str((P/(base+".nnp")).relative_to(ROOT)),reference_sha256=c["sha256"],
          parent_input=str((P/(base+".nnp")).relative_to(ROOT)),parent_input_sha256=c["sha256"],
          density=density,changes=["Single-factor controls vs 46 nm square / 12.870197 nm pitch, paired TEM row 6."],
          geometry_change="A: extend xy with five edge intervals each side; B: change z pitch and equivalent cap grid. See individual controls.",
          selection="1541 TEM row 6 retained from 25 K calibration, only the central dot quantized.")
    m["conversion_rules"]["layer_geometry"]="Three vertically aligned dots, four barriers, padded z periodic. See case pitch."
    m["conversion_rules"]["optics"]="Ground electron and valence states within 1 meV; direct interaction on frozen states in postprocessing."
    for token in ("xy57.5","zEDS","zFine"):
        n=f"1541_Al10_{token}.25K"
        cfg=copy.deepcopy(c)
        geom=cfg["geometry"]
        s=src
        if token=="xy57.5":
            L=57.5
            cfg["control"]="lateral period only, quantum box fixed"
            assert s.count("[-23.0,23.0]")==14
            s=s.replace("[-23.0,23.0]","[-28.75,28.75]")
            for sign in [-1,1]:
                old="        line { pos = %d spacing = 1.15 }"%(sign*23)
                new="        line { pos = %s spacing = 1.15 }"%(sign*28.75)
                assert s.count(old)==2
                s=s.replace(old,(new+"\n"+old if sign<0 else old+"\n"+new))
            geom.update(xy_half_nm=L/2,lateral_period_nm=L)
        else:
            L=g["lateral_period_nm"]
            cfg["control"]="Al-to-Al pitch from 1541 EDS; remesh displaced interfaces, preserve near-WL target spacing"
            a,w,h=g["AlGaN_nm"],g["WL_nm"],g["h_nm"]
            p=g["pitch_nm"]
            newcap=pitch-a-w
            assert newcap>h
            adjust={}
            for j in range(4):
                offsets=[0,a]+([a+w,a+w+h,a+w+3.] if j<3 else [a+4.13])
                for u in offsets:adjust[f"{p*j+u:.10f}"]=f"{pitch*j+u:.10f}"
                if j<3:
                    adjust[f"{p*j+a+w+6.2:.10f}"]=f"{pitch*j+a+w+newcap-.65:.10f}"
            bounds=[pitch+1.07,2*pitch+2.56]
            for old,new in zip(cfg["quantum_bounds_nm"][2],bounds):adjust[f"{old:.10f}"]=f"{new:.10f}"
            s=re.sub(r"\d+\.\d{10}(?!\d)",lambda r:adjust.get(r[0],r[0]),s)
            geom.update(pitch_nm=pitch,GaN_nm=newcap)
            geom["central_quantum_box_nm"]["z"]=bounds
            cfg["quantum_bounds_nm"][2]=bounds
            if token=="zFine":
                cfg["control"]="EDS pitch unchanged. Add top interface and trisect 0.240 nm gap at all 3 axial apices"
                for j in range(3):
                    end=(j+1)*pitch
                    line=f"        line {{ pos = {end:.10f} spacing = 0.45 }}"
                    assert s.count(line)==1
                    target=[end-(newcap-h)*f/3 for f in (3,2,1)]
                    added="".join(f"        line {{ pos = {q:.10f} spacing = 0.42 }}\n" for q in target)
                    s=s.replace(line,added+line)
        assert s.split("database {")[1]==src.split("database {")[1]
        assert s.count("semiellipsoid")==3 and s.count("cuboid")==7
        rho=1e14/L**2
        assert rho>density["lower_bound"]
        cfg["density_per_layer_cm-2"]=rho
        s=f"# 1541 {token}: n_QD = {rho:.9g} cm^-2 per layer > 3.0e10, periodic square proxy. Sensitivity only.\n"+s
        path=I/(n+".nnp")
        save(path,s)
        cfg["sha256"]=sha(path)
        m["cases"][n]=cfg
        print(n,rho,geom["pitch_nm"],geom["GaN_nm"])
    target=I/"variants.json"
    if target.exists():
        old=json.loads(target.read_text())
        if len(old["cases"])==2:
            assert all(m["cases"][n]==v for n,v in old["cases"].items())
            save(I/"variants_pair.json",target.read_bytes())
            target.write_text(json.dumps(m,ensure_ascii=False,indent=2)+"\n")
    dump(target,m)

if __name__=="__main__":main()
