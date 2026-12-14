from pathlib import Path
import copy
import hashlib
import json
import re
import shutil

root=Path.cwd()/"nextnano"/"input"
old=root/"2026-12-05_1541_deep_valence"
new=root/"2026-12-06_1541_deep_crosscheck"
source=old/"1541_deep320.nnp"
spec=json.loads((old/"variants.json").read_text())
base=spec["native_deep"]
reference=root/"2026-11-03_III-N_material_params"/"params.csv"
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(source)==base["input_sha256"]
assert sha(reference)==spec["params_sha256"]
shutil.copyfile(reference,new/"params_snapshot.csv")
text=source.read_text(encoding="utf-8-sig")
cases={}
for label,limit,n in (("1541_xyp75",7.5,144),("1541_xyp95",9.5,192),("1541_xyp45",4.5,240)):
    variant=re.sub(r'x = \[-14.343,14.343\] y = \[-14.343,14.343\]',
                   f'x = [-{limit:.10g},{limit:.10g}] y = [-{limit:.10g},{limit:.10g}]',text)
    assert variant!=text
    variant=variant.replace("num_ev = 320",f"num_ev = {n}").replace("max_num = 320",f"max_num = {n}")
    output=new/f"{label}.nnp"
    output.write_text(variant,encoding="utf-8")
    g=copy.deepcopy(base["geometry"])
    for axis in "xy":
        g["central_quantum_box_nm"][axis]=[-limit,limit]
    cases[label]={"geometry":g,"materials":base["materials"],"record_ids":base["record_ids"],"states":n,"sha256":sha(output)}
(new/"variants.json").write_text(json.dumps({"temperature_K":15,"params_sha256":sha(reference),
    "parent_input":str(source.relative_to(root)),"parent_input_sha256":sha(source),
    "parent_conversion_rules":spec["parent_conversion_rules"],"cases":cases},indent=2,ensure_ascii=False)+"\n")


