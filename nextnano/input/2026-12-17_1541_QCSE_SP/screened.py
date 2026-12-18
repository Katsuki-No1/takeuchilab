"""Independently target the zero-source transition with x=0.4, keeping the same WL."""
from pathlib import Path
import json,sys,re
from runpy import run_path
from copy import deepcopy
here=Path(__file__).resolve().parent
pr=run_path(str(here/"prepare.py"))
old,src,sha,write=[pr[k] for k in ("old","src","sha","write")]
path=here/"screened.json"
data=json.loads((path if path.exists() else here/"variants.json").read_text())
if not path.exists():
    data={k:data[k] for k in ("sample_id","params_sha256","TEM_path","TEM_sha256","conversion_rules","density","bulk_source","targets_eV")}
    data.update(cases={})
old["create"].__globals__.update(HERE=here,OUT=pr["out"])
name,D,h,on=sys.argv[1:]
tmp=dict(cases={})
# only create intermediate parent in memory
storage={}
def capture(path,content): storage[path]=content
old["create"].__globals__.update(write=capture,sha=lambda path: "" if path in storage else sha(path))
old["create"](src,tmp,40,name,float(D),float(h)+1,"zero-source trial, D fixed, H includes WL",[])
entry=tmp["cases"]["Q40_"+name]
t=next(iter(storage.values()))
t=t.replace("num_ev = 4","num_ev = 8").replace("kp_6band { num_ev = 8","kp_6band { num_ev = 16").replace("max_num = 12","max_num = 16")
assert on in ["yes","no","partial"]
if on=="partial":
    frac=.4
    entry["source_fraction"]=frac
    entry["source_control"]="Scale Psp and eij in every material to model fixed compensation. Unscaled d_ij only used upstream."
    entry["unscaled_materials"]=deepcopy(entry["materials"])
    for m in entry["materials"].values():
        for k in ["Psp","e31","e33","e15"]: m[k]*=frac
    t,n=re.subn(r"((?:p1|e31|e33|e15) = )(-?[0-9.]+)",lambda m:m[1]+format(float(m[2])*frac,".11g"),t)
    assert n==16
if on=="no": t=t.replace("pyro_density = yes piezo_density = yes","pyro_density = no piezo_density = no").replace("output_polarization_charge_components {}","")
f=here/(name+".nnp")
write(f,t)
entry.update(sha256=sha(f),control="polarization charge source "+on)
data["cases"][name]=entry
path.write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n")
write(here/"second.ps1",(here/"run.ps1").read_text().replace("variants.json","screened.json"))
