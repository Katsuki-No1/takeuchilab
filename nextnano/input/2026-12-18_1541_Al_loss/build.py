from pathlib import Path
import csv,json,sys,copy
import numpy as np
here=Path(__file__).resolve().parent
root=here.parents[2]
out=root/"nextnano/output"/here.name
out.mkdir(exist_ok=True)
orig=here.parent/"2026-12-17_1541_QCSE_SP"
ref=here.parent/"2026-11-03_III-N_material_params"
p=here.parent/"2026-12-03_InGaN_QD_preliminary"
sys.path.insert(0,str(p))
import prepare as m
sha=m.digest
def write(file,content):
    if isinstance(content,str):content=content.encode()
    if file.exists():assert file.read_bytes()==content,file
    else:file.write_bytes(content)
def build():
    src=json.loads((orig/"screened.json").read_text())
    c=src["cases"]["source40"]
    tem=root/src["TEM_path"]
    template=orig/"source40.nnp"
    assert sha(tem)==src["TEM_sha256"] and sha(template)==c["sha256"]
    assert sha(ref/"params.csv")==src["params_sha256"]==sha(orig/"params_snapshot.csv")
    for file,f in [(ref/"params.csv","params_snapshot.csv"),(ref/"README.md","material_reference.md"),(orig/"run.ps1","run.ps1")]:
        write(here/f,file.read_bytes())
    rows={r["record_id"]:r for r in csv.DictReader((ref/"params.csv").open(encoding="utf-8-sig"))}
    assert len(rows)==135
    m.TEMP_K=300.;m.WL_X=.1;m.QD_X=.4
    ids=set()
    data=m.make_materials(rows,ids)
    assert sorted(ids)==c["record_ids"] and len(ids)==110
    keys={"GaN":"GaN","WL_In10":"WL_In20","QD_In40":"QD_In25","Barrier_Al10":"Barrier_Al10","Barrier_Al20":"Barrier_Al20"}
    raw={k:m.derive(data[v]) for k,v in keys.items()}
    material=copy.deepcopy(raw)
    # Same residual polarization source in all three structures. No pump fit.
    for d in material.values():
        for k in ["Psp","e31","e33","e15"]:d[k]*=.4
    block=lambda ks:"".join(m.material_block(k,material[k]) for k in ks)+"}\n"
    tmpl=template.read_text()
    for k,v in c["materials"].items():
        assert m.material_block(k,v).strip() in m.material_block(k,material[k])
    manifest={k:src[k] for k in ["sample_id","params_sha256","TEM_path","TEM_sha256","density","conversion_rules"]}
    manifest["conversion_rules"].update(conditions="300 K Varshni, fixed lattice. 40% of the nominal polarization source kept in all materials, no pump.",representative_TEM="B medians from 39 TEM points, height includes WL",optics="No PL calculation")
    manifest.update(parent_input=str(template.relative_to(root)),parent_sha256=sha(template),recipe_sha256=sha(p/"prepare.py"),record_ids=sorted(ids),unscaled=raw,cases={})
    base=tmpl[:tmpl.index("    binary_wz {")].replace("temperature = 25.0","temperature = 300.0")
    base=base.replace("num_ev = 8","num_ev = 2").replace("num_ev = 16","num_ev = 2").replace("max_num = 16","max_num = 2").replace("amplitudes = yes","amplitudes = no")
    for perc,key in [(0,"GaN"),(10,"Barrier_Al10"),(20,"Barrier_Al20")]:
        label="Al%02d"%perc
        ks=["GaN","WL_In10","QD_In40"]+([key] if perc else [])
        file=here/(label+".nnp")
        text=base.replace("Barrier_Al10",key)+block(ks)
        write(file,f"# {label} 1541 300 K fixed source s=0.4\n"+text.split("\n",1)[1])
        g=dict(c["geometry"],AlGaN_x=perc/100,geometry_kind="1541 B, two independent TEM medians")
        manifest["cases"][label]=dict(sha256=sha(file),geometry=g,source_fraction=.4,materials={k:material[k] for k in ks},insertion_material=key)
    bulk=(p/"material_check.nnp").read_text().replace("temperature = 15.0","temperature = 300.0")
    t=bulk[:bulk.index("    region { line")]
    for i,k in enumerate(material):
        t+=f'    region {{ line {{ x = [{8*i},{8*i+8}] }} binary {{ name = "{k}" }} }}\n'
    t+=bulk[bulk.index("}\ngrid {"):bulk.index("    binary_wz {")]+block(material)
    write(here/"bulk.nnp",t)
    manifest["bulk"]=dict(sha256=sha(here/"bulk.nnp"),order=list(material))
    write(here/"variants.json",json.dumps(manifest,ensure_ascii=False,indent=2)+"\n")
def verify():
    d=json.loads((here/"variants.json").read_text())
    assert sha(out/"bulk/bulk.nnp")==d["bulk"]["sha256"]
    table=np.loadtxt(out/"bulk/bias_00000/bandedges.dat",skiprows=1)
    result={}
    values={k:v for c in d["cases"].values() for k,v in c["materials"].items()}
    for i,k in enumerate(d["bulk"]["order"]):
        x=table[(table[:,0]>8*i+.5)&(table[:,0]<8*(i+1)-.5)]
        vb=x[:,2:5].max(axis=1)
        assert len(vb)>0
        np.testing.assert_allclose(vb,values[k]["Evmax"],atol=1e-7,rtol=0)
        np.testing.assert_allclose(x[:,1]-vb,values[k]["gap_at_T"],atol=1e-7,rtol=0)
        result[k]=[vb[0],x[0,1]-vb[0]]
    write(out/"bulk_verified.json",json.dumps(result,indent=2)+"\n")
    print(result)
if __name__=="__main__":verify() if "verify" in sys.argv else build()
