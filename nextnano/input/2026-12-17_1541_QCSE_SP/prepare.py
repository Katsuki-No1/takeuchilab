"""1541. Match the low-density endpoint by h only and obtain two sets of basis functions."""
from pathlib import Path
import json,hashlib,csv,re
from runpy import run_path
from copy import deepcopy
import numpy as np
base=Path(__file__).resolve().parent
root=base.parents[2]
prev=base.parent/"2026-12-16_1541_CWPL_shape_In30_40"
pout=root/"nextnano/output"/prev.name
out=pout.parent/base.name
out.mkdir(exist_ok=True)
old=run_path(str(prev/"prepare.py"))
sha=old["sha"]
write=old["write"]
src=json.loads((old["OLD"]/"variants.json").read_text())
check=old["verify"]
check.__globals__.update(HERE=base,OUT=out)
check(src)
check.__globals__.update(HERE=prev,OUT=pout)
source=json.loads((prev/"variants.json").read_text())
r=json.loads((pout/"summary.json").read_text())["runs"]
a,b=r["Q30_r34"],r["Q30_h2276"]
hc=1239.841984
target={str(x):hc/x for x in [530,520,514.8,507]}
slope=(b["photon_eV"]-a["photon_eV"])/.013
h0=2.263+(target["530"]-a["photon_eV"])/slope
h=round(h0,2)
data={k:source[k] for k in ("sample_id","params_sha256","TEM_path","TEM_sha256","conversion_rules","density","bulk_source")}
data.update(parent_manifest_sha256=sha(prev/"variants.json"),parent_results_sha256=sha(pout/"summary.json"),
            targets_eV=target,h0_nm=h0,h_nm=h,local_slope=slope,source_cases=["Q30_r34","Q30_h2276"],cases={})
assert sha(root/data["TEM_path"])==data["TEM_sha256"]
c=source["cases"]["Q30_r34"]
file=prev/"Q30_r34.nnp"
assert sha(file)==c["sha256"]
g=deepcopy(c["geometry"])
g.update(h_nm=h,height_including_WL_nm=h+1,geometry_kind="fixed D 34; h trial from 530 nm")
text=file.read_text()
for i in range(3):
    z=i*g["pitch_nm"]+g["AlGaN_nm"]+g["WL_nm"]
    oldtop=f"top = [0,0,{z+2.263:.10f}]"
    assert text.count(oldtop)==1
    text=text.replace(oldtop,f"top = [0,0,{z+h:.10f}]")
grid=old["lattice"](g)
text=re.sub(r"(?<=    zgrid \{\n).*?(?=    \}\n\}\nclassical)",grid,text,flags=re.S)
text=text.replace("num_ev = 4","num_ev = 8").replace("kp_6band { num_ev = 8","kp_6band { num_ev = 16").replace("max_num = 12","max_num = 16")
for name,on in [("polar","yes"),("flat","no")]:
    t=text.replace("pyro_density = yes piezo_density = yes",f"pyro_density = {on} piezo_density = {on}")
    if on=="no": t=t.replace("output_polarization_charge_components {}","")
    assert t.split("database {")[1]==file.read_text().split("database {")[1]
    path=base/(name+".nnp")
    write(path,f"# 1541 h={h} nm, fixed strain model, polarization charge {on}\n"+t.split("\n",1)[1])
    data["cases"][name]=dict(c,geometry=g,parent_file=str(file.relative_to(root)),parent_input_sha256=sha(file),
                control="polarization charge source "+on,sha256=sha(path))
write(base/"variants.json",json.dumps(data,indent=2,ensure_ascii=False)+"\n")
print(h0,h,target)
