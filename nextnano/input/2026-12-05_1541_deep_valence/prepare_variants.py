from __future__ import annotations

import csv
import copy
import json
import re
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
PARENT=HERE.parent/"2026-12-03_InGaN_QD_preliminary"
sys.path.insert(0,str(PARENT))
import prepare as model

parent=json.loads((HERE/"parent_parameters.json").read_text(encoding="utf-8"))
base=parent["cases"]["1541_QD_48"]
snapshot=HERE/"params_snapshot.csv"
source=HERE.parent/model.DB_PATH
if model.digest(snapshot)!=parent["params_sha256"] or model.digest(snapshot)!=model.digest(source):
    raise ValueError("Material CSV changed after the validated run")

with snapshot.open(encoding="utf-8-sig") as stream:
    rows={row["record_id"]:row for row in csv.DictReader(stream)}
tem_file=model.REPO/base["geometry"]["TEM_table"]
assert model.digest(tem_file)==base["geometry"]["TEM_table_sha256"]
with tem_file.open(encoding="utf-8-sig") as stream:
    tem=[r for r in csv.DictReader(stream) if r["サンプル"]=="1541"]
keys=("直径 D (nm)","高さ h (nm)")
chosen=base["geometry"]["chosen_TEM_row"]
# Hold the image-analysis group and respect the inherited cap thickness.
eligible=[r for r in tem if r["資料内区分"]==chosen["資料内区分"] and
          float(r[keys[1]])<base["geometry"]["GaN_nm"]]
# In each height interval select the measured pair with closest diameter.
low=min((r for r in eligible if 3.2<=float(r[keys[1]])<=3.8),key=lambda r:abs(float(r[keys[0]])-base["geometry"]["D_nm"]))
mid=min((r for r in eligible if 4.1<=float(r[keys[1]])<=4.4),key=lambda r:abs(float(r[keys[0]])-base["geometry"]["D_nm"]))
def geometry(r):
    return dict(D_nm=float(r[keys[0]]),h_nm=float(r[keys[1]]),chosen_TEM_row=r)

definitions={
    "1541_shape_low":(geometry(low),"Measured paired dimensions from the same TEM group, height 3.2–3.8 nm, closest diameter to baseline."),
    "1541_shape_mid":(geometry(mid),"Measured paired dimensions from the same TEM group, height 4.1–4.4 nm, closest diameter to baseline."),
    "1541_qd_in22":(dict(QD_x=.22),"QD In composition nominal 25% minus 3 percentage points, sensitivity only."),
    "1541_qd_in28":(dict(QD_x=.28),"QD In composition nominal 25% plus 3 percentage points, sensitivity only."),
    "1541_wl_thick":(dict(WL_nm=2.16),"Minimum of the three narrowest apparent 1541 EDS FWHM bands; sensitivity marker, not a measured WL thickness."),
    "1541_wl_in17":(dict(WL_x=.17),"WL user provisional 20% minus 3 percentage points, sensitivity only."),
    "1541_wl_in23":(dict(WL_x=.23),"WL user provisional 20% plus 3 percentage points, sensitivity only."),
}
cases={}
for name,(delta,reason) in definitions.items():
    g=copy.deepcopy(base["geometry"])
    g.update(delta)
    # The 2.16-nm case keeps the measured pitch and Al thickness. If the new
    # cap is fractionally shorter than the dot, the resulting overlap would
    # enter the following barrier; use an explicit constant-GaN-cap control.
    if "WL_nm" in delta:
        g["pitch_nm"]+=g["WL_nm"]-base["geometry"]["WL_nm"]
        reason+=" Keep the inherited GaN cap and Al thickness; total pitch increases by the changed WL thickness."
    # The lateral period is inherited to avoid changing areal density with the dot dimensions.
    model.WL_X=g["WL_x"]
    model.QD_X=g["QD_x"]
    used=set()
    mats={k:model.derive(v) for k,v in model.make_materials(rows,used).items() if k!="Barrier_Al20"}
    source_text=model.make_input(mats,g,"QD_center")
    source_text=source_text.replace("kp_6band { num_ev = 8 }","kp_6band { num_ev = 12 }")
    source_text=source_text.replace("max_num = 8 amplitudes = yes probabilities = yes",
                                    "max_num = 12 amplitudes = yes probabilities = yes energy_shift = not_shifted")
    location=HERE/f"{name}.nnp"
    location.write_text(source_text,encoding="utf-8")
    cases[name]={"geometry":g,"materials":mats,"record_ids":sorted(used),"reason":reason,"sha256":model.digest(location)}
    print(name,g["D_nm"],g["h_nm"],g["WL_nm"],g["QD_x"],g["WL_x"],flush=True)
check_name="1541_shape_low_fixedbox"
check_case=copy.deepcopy(cases["1541_shape_low"])
check_box=copy.deepcopy(base["geometry"]["central_quantum_box_nm"])
check_case["geometry"]["central_quantum_box_nm"]=check_box
coords=" ".join(axis+" = ["+",".join(model.number(i) for i in check_box[axis])+"]" for axis in "xyz")
low_source=(HERE/"1541_shape_low.nnp").read_text(encoding="utf-8")
source_text,count=re.subn(r'(name = "active"\s+)[^\n]+',lambda m:m[1]+coords,low_source,count=1)
assert count==1
location=HERE/f"{check_name}.nnp"
location.write_text(source_text,encoding="utf-8")
check_case["sha256"]=model.digest(location)
check_case["reason"]="Repeat the low-height measured geometry with the same quantum box dimensions and position as the baseline; physical layers, dot and mesh match 1541_shape_low."
cases[check_name]=check_case
fixedpath=HERE/"1541_deep320.nnp"
records={"temperature_K":15,"params_sha256":model.digest(snapshot),
         "parent_conversion_rules":parent["parent_conversion_rules"],
         "native_deep":{"source_input":"2026-12-05_InGaN_PLE_optical_edges/1541_QD_48.nnp",
                        "input_sha256":model.digest(fixedpath),"valence_count":320,"arpack_cutoff_eV":.45,
                        "arpack_accuracy":1e-7,"geometry":base["geometry"],
                        "materials":base["actual_material_values"],"record_ids":base["record_ids"]},
         "cases":cases}
(HERE/"variants.json").write_text(json.dumps(records,indent=2,ensure_ascii=False,allow_nan=False)+"\n")

