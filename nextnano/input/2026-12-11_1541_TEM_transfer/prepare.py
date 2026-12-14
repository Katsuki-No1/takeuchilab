import csv
import hashlib
import json
from pathlib import Path
import re
import shutil

ROOT = Path(__file__).resolve().parents[3]
IN = Path(__file__).resolve().parent
PREV = IN.parent/"2026-12-10_1541_Al_directional"
CSV = ROOT/"TEM_QD/量子ドットのTEM解析/1541_10nm_5nm_Jun.csv"
MATERIAL = IN.parent/"2026-11-03_III-N_material_params/params.csv"
BASE = "1541_Al10_25K"
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    manifest = json.loads((PREV/"variants.json").read_text())
    original = manifest["cases"][BASE]
    assert sha(MATERIAL) == sha(PREV/"params_snapshot.csv") == manifest["params_sha256"]
    assert sha(PREV/f"{BASE}.nnp") == original["sha256"]
    with MATERIAL.open(encoding="utf-8-sig", newline="") as f:
        material_rows = list(csv.DictReader(f))
    assert len(material_rows) == 135
    rows = []
    with CSV.open(encoding="utf-8-sig", newline="") as f:
        for line, row in enumerate(csv.reader(f), 1):
            if line == 1 or not row[1]:
                continue
            group = row[15] or group
            d,h = map(float,row[9:11])
            rows.append(dict(line=line, label=row[1], image=row[2], group=group,
                             D_nm=d,h_nm=h,V_proxy_nm3=3.141592653589793*d*d*h/6))
    assert len(rows) == 39
    rows.sort(key=lambda r:r["V_proxy_nm3"])
    cuts = [0,10,20,30,39]
    bins = []
    selected = []
    for b, (lo,hi) in enumerate(zip(cuts,cuts[1:]),1):
        chunk = rows[lo:hi]
        for r in chunk:
            r["bin"] = b
        # The joint medoid uses globally comparable robust scales.
        medoid = min(chunk,key=lambda a:sum(((a["D_nm"]-r["D_nm"])/10)**2+
                                           ((a["h_nm"]-r["h_nm"])/2)**2 for r in chunk))
        selected.append((f"1541_Al10_bin{b}.25K",medoid))
        bins.append([r["line"] for r in chunk])
    selected.append(("1541_Al10_anchor.25K",next(r for r in rows if r["line"]==6)))
    src=(PREV/f"{BASE}.nnp").read_text()
    # 3 repeated layers and 4 Al intervals are retained. Increase the GaN
    # cap to 7.10 nm in every case to accommodate the largest measured h.
    base_g=original["geometry"]
    p=base_g["AlGaN_nm"]+base_g["WL_nm"]+7.10
    a=base_g["AlGaN_nm"]; w=base_g["WL_nm"]
    x=23.
    cases={}
    for name,row in selected:
        d,h=row["D_nm"],row["h_nm"]
        region=[]
        grid=[(-8,.9)]
        for i in range(4):
            z=i*p
            region.append(f'    region {{ cuboid {{ x = [-{x},{x}] y = [-{x},{x}] z = [{z:.10f},{z+a:.10f}] }} binary {{ name = "Barrier_Al10" }} }}')
            grid.extend([(z,.45),(z+a,.32)])
            if i<3:
                region.append(f'    region {{ cuboid {{ x = [-{x},{x}] y = [-{x},{x}] z = [{z+a:.10f},{z+a+w:.10f}] }} binary {{ name = "WL_In15" }} }}')
                region.append(f'    region {{ semiellipsoid {{ base_x = [-{d/2},{d/2}] base_y = [-{d/2},{d/2}] base_z = [{z+a+w:.10f},{z+a+w:.10f}] top = [0,0,{z+a+w+h:.10f}] }} binary {{ name = "QD_In18p85" }} }}')
                grid.extend([(z+a+w,.32),(z+a+w+3.0,.42),(z+a+w+6.2,.42)])
        grid.append((3*p+a+4.13,.9))
        grid_text = "\n".join(f"        line {{ pos = {z:.10f} spacing = {s} }}" for z,s in grid)
        xy = "\n".join(f"        line {{ pos = {z} spacing = {s} }}" for z,s in [(-23,1.15),(-19,.96),(0,.96),(19,.96),(23,1.15)])
        head=src[:src.index("    region { cuboid")]
        geo=head+"\n".join(region)+"\n}\ngrid {\n"
        geo+="    xgrid {\n"+xy+"\n    }\n    ygrid {\n"+xy+"\n    }\n    zgrid {\n"+grid_text+"\n    }\n}\n"
        tail=src[src.index("classical {"):]
        tail,count=re.subn(r'x = \[-14\.343,14\.343\] y = \[-14\.343,14\.343\] z = \[[^\]]+\]',
                           f'x = [-20.5,20.5] y = [-20.5,20.5] z = [{p+1.07:.10f},{2*p+2.56:.10f}]',tail)
        assert count==1
        tail=tail.replace("Gamma { num_ev = 6 }","Gamma { num_ev = 4 }").replace("kp_6band { num_ev = 12 }","kp_6band { num_ev = 8 }")
        path=IN/f"{name}.nnp"
        path.write_text("# 1541 TEM geometry sensitivity, 25 K. See variants.json.\n"+geo[geo.index("global {"):]+tail)
        cfg={**original,"sha256":sha(path),"geometry":{**base_g,"D_nm":d,"h_nm":h,"chosen_TEM_row":row,
                 "pitch_nm":p,"GaN_nm":7.10,"xy_half_nm":x,"lateral_period_nm":2*x,
                 "central_quantum_box_nm":{"x":[-20.5,20.5],"y":[-20.5,20.5],
                                          "z":[p+1.07,2*p+2.56]}},
             "TEM":row,"quantum_bounds_nm":[[-20.5,20.5],[-20.5,20.5],[p+1.07,2*p+2.56]],
             "Gamma_states":4,"kp6_states":8}
        cases[name]=cfg
    shutil.copyfile(MATERIAL,IN/"params_snapshot.csv")
    shutil.copyfile(PREV/"material_reference.md",IN/"material_reference.md")
    (IN/"variants.json").write_text(json.dumps({**manifest,"cases":cases,
        "changes":["Four TEM medoids and one reference geometry at 25 K",
                   "Use the same expanded periodic cell and prescribed grid in all cases"],
        "grid_factor":None,"quantum_padding_nm":None,"TEM_path":str(CSV.relative_to(ROOT)),
        "TEM_sha256":sha(CSV),"TEM_rows":rows,"TEM_bins":bins,
        "parent_input_sha256":original["sha256"],"parent_input":str((PREV/f"{BASE}.nnp").relative_to(ROOT)),
        "geometry_change":"common 46 nm xy cell and 7.10 nm GaN cap; same Al and WL widths, 3 repeats",
        "selection":"joint medoid of fixed rank quartiles of pi D^2 h/6, metric scales 10 nm and 2 nm; anchor from previous input"},
        ensure_ascii=False,indent=2)+"\n")
    print([(n,r["line"],r["D_nm"],r["h_nm"]) for n,r in selected])
if __name__=="__main__":
    main()
