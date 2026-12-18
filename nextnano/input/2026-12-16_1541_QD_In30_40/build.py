"""Matched 1541 composition sweep using the D geometry and a thinner, lower-In WL."""
import csv
import json
import re
import sys
from pathlib import Path
from copy import deepcopy

here = Path(__file__).resolve().parent
root = here.parents[2]
out = root / "nextnano/output" / here.name
parent = here.parent / "2026-12-12_1541_density_check"
reference = here.parent / "2026-11-03_III-N_material_params"
models = here.parent / "2026-12-03_InGaN_QD_preliminary"
sys.path.insert(0, str(models))
import prepare as model

def write(path, content):
    data = content.encode() if isinstance(content, str) else content
    if path.exists():
        if path.read_bytes() != data:
            raise FileExistsError(path)
        return
    path.write_bytes(data)

def geometry_text(template, g):
    pitch, al, wl, h = (g[k] for k in ("pitch_nm", "AlGaN_nm", "WL_nm", "h_nm"))
    assert g["GaN_nm"] > h
    grid = [(-8., .9)]
    for i in range(4):
        z = i*pitch
        grid.extend([(z, .45), (z+al, .32)])
        if i == 3:
            grid.append((z+al+4.13, .9))
            break
        base = z+al+wl
        top = base+h
        # Explicit internal WL planes and a trisected GaN gap above the apex.
        grid.extend((z+al+wl*k/5, .32) for k in range(1,6))
        grid.extend([(base+3, .42), (top, .42)])
        grid.extend((top+(g["GaN_nm"]-h)*k/3,.42) for k in [1,2])
        old = f"{z+al+1.9:.10f}"
        oldtop = f"{z+al+1.9+h:.10f}"
        assert template.count(old)==4 and template.count(oldtop)==2
        template=template.replace(old,f"{base:.10f}").replace(oldtop,f"{top:.10f}")
    assert all(a[0]<b[0] for a,b in zip(grid,grid[1:]))
    zlines="".join(f"        line {{ pos = {z:.10f} spacing = {dx:g} }}\n" for z,dx in grid)
    template,n=re.subn(r"(?<=    zgrid \{\n).*?(?=    \}\n\}\nclassical)",lambda _:zlines,template,flags=re.S)
    assert n==1
    return template

def build():
    out.mkdir(parents=True,exist_ok=True)
    original=json.loads((parent/"variants.json").read_text())
    stem="1541_Al10_zFine.25K"
    old=original["cases"][stem]
    src=parent/(stem+".nnp")
    csv_path=reference/"params.csv"
    assert model.digest(src)==old["sha256"]
    assert model.digest(csv_path)==original["params_sha256"]==model.digest(parent/"params_snapshot.csv")
    assert model.digest(root/original["TEM_path"])==original["TEM_sha256"]
    assert model.digest(root/old["geometry"]["Al_EDS_table"])==old["geometry"]["Al_EDS_sha256"]
    write(here/"params_snapshot.csv",csv_path.read_bytes())
    write(here/"material_reference.md",(reference/"README.md").read_bytes())
    rows={r["record_id"]:r for r in csv.DictReader(csv_path.open(encoding="utf-8-sig"))}
    assert len(rows)==135 and len(old["record_ids"])==110
    model.TEMP_K=25.
    model.WL_X=.10
    manifest={k:original[k] for k in ["sample_id","params_sha256","TEM_path","TEM_sha256","density","conversion_rules"]}
    manifest.update(parent_input=str(src.relative_to(root)),parent_sha256=model.digest(src),
                    recipe_sha256=model.digest(models/"prepare.py"),cases={})
    rules=manifest["conversion_rules"]
    rules["conditions"]="25 K, Varshni on, fixed lattice. Strain and classical Poisson then Gamma and six-band valence. No pump."
    rules["bowing"]="Eg, Psp and AlGaN alpha/beta use selected rows. alpha meV/K divided by 1000. ac_l=a1+D1, ac_t=a2+D2. A7 omitted."
    rules.pop("QD_HH_alternative",None)
    materials={}
    for percent in (30,35,40):
        case=deepcopy(old)
        g=case["geometry"]
        model.QD_X=percent/100
        g.update(WL_x=.10, WL_nm=1., QD_x=model.QD_X, GaN_nm=g["pitch_nm"]-g["AlGaN_nm"]-1.)
        g.pop("In_EDS_table")
        g.pop("In_EDS_sha256")
        case["control"]="Only QD In varies across this series. TEM height is the protrusion."
        used=set()
        values=model.make_materials(rows,used)
        assert sorted(used)==case["record_ids"]
        qname=f"QD_In{percent}"
        keys={"GaN":"GaN","WL_In10":"WL_In20",qname:"QD_In25","Barrier_Al10":"Barrier_Al10"}
        case["materials"]={k:model.derive(values[v]) for k,v in keys.items()}
        materials.update(case["materials"])
        template=geometry_text(src.read_text(),g)
        for original_name,new_name in [("WL_In15","WL_In10"),("QD_In18p85",qname)]:
            block=model.material_block(original_name,old["materials"][original_name])
            assert template.count(block)==1
            replacement=model.material_block(new_name,materials[new_name])
            template=template.replace(block,replacement).replace(original_name,new_name)
        for k,v in case["materials"].items():
            assert template.count(model.material_block(k,v))==1
        name=f"1541_QD{percent}_WL10.25K"
        path=here/(name+".nnp")
        write(path,f"# {name}  WL 1 nm, height above WL. See variants.json.\n"+template[template.index("global {"):])
        case["sha256"]=model.digest(path)
        manifest["cases"][name]=case
        print(name, g["GaN_nm"], materials[qname]["gap_at_T"])
    base=(models/"material_check.nnp").read_text().replace("temperature = 15.0","temperature = 25.0")
    bulk=base[:base.index("    region { line")]
    for i,k in enumerate(materials):
        bulk+=f'    region {{ line {{ x = [{8*i},{8*i+8}] }} binary {{ name = "{k}" }} }}\n'
    bulk+=base[base.index("}\ngrid {"):base.index("    binary_wz {")].replace("pos = 40","pos = 48")
    bulk+="".join(model.material_block(k,v) for k,v in materials.items())+"}\n"
    write(here/"bulk.nnp",bulk)
    manifest["bulk"]={"sha256":model.digest(here/"bulk.nnp"),"order":list(materials)}
    write(here/"variants.json",json.dumps(manifest,ensure_ascii=False,indent=2)+"\n")

if __name__=="__main__":
    build()
