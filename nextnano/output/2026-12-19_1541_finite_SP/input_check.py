"""Static input audit. Only existing grid coordinates and settings are read."""
from pathlib import Path
from hashlib import sha256
import json
import runpy

import numpy as np
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt, font_manager as fm

out = Path(__file__).resolve().parent
root = out.parents[2]
inp = root / "nextnano/input" / out.name
ref = root / "nextnano/output/2026-12-18_1541_Al_loss/Al10"
paths = [inp/"build.py", inp/"conditions.template.json", *(ref/f"grid_{a}.dat" for a in "xyz")]
box = runpy.run_path(str(paths[0]))["BOX"]
cfg = json.loads(paths[1].read_text())
xyz = {a: np.loadtxt(p, skiprows=1)[:, 0] for a, p in zip("xyz", paths[2:])}
for a in "xy":
    assert list(xyz[a][[0, -1]]) == box[a]
z = (xyz["z"] >= box["z"][0]) & (xyz["z"] <= box["z"][1])
shape = [len(xyz["x"])-1, len(xyz["y"])-1, int(z.sum())]
n = int(np.prod(shape))
pairs = [(8, 16), (16, 32), (cfg["electron_states"], cfg["hole_states"])]
rows = [dict(e=e, h=h, bytes_e=n*8*e, bytes_h=n*6*16*h) for e, h in pairs]
audit = dict(method="Static estimate only. No new solver run. Previous finite input at b74ad30.",
             sha256={str(p.relative_to(root)): sha256(p.read_bytes()).hexdigest() for p in paths},
             grid_nm={a: v.tolist() for a, v in xyz.items()}, selected_z_indices=np.flatnonzero(z).tolist(),
             reference_quantum_box_xy_nm=[-20.5, 20.5], new_quantum_box_nm=box,
             source_mask_before="all GaN if rate positive",
             source_mask_after="active stack and cap from z=0 nm, no buffer/donor/contact generation",
             shape_estimate=shape, unique_points_estimate=n, vectors=rows,
             storage="one real float64 per Gamma level and six complex128 components per kp6 level per point",
             exclusions="No ARPACK workspaces, matrices, Poisson, strain, currents, OS or other allocations.",
             memory_snapshot_JST="2026-12-19 15:25:50", win32_os_KiB=dict(
                 TotalVisibleMemorySize=14406908, FreePhysicalMemory=2210648))
(out/"input_check.json").write_text(json.dumps(audit, indent=2)+"\n")

for font in ("meiryo.ttc", "meiryob.ttc"):
    fm.fontManager.addfont("/mnt/c/Windows/Fonts/" + font)
ink, muted, blue, teal, red = "#142E49", "#4E6375", "#2C649E", "#007F74", "#B4462E"
mpl.rcParams.update({"font.family":"Meiryo", "font.size":11, "text.color":ink,
                     "xtick.color":muted, "ytick.color":ink, "axes.unicode_minus":False})
fig = plt.figure(figsize=(13, 6.2), facecolor="white")
def text(x, y, s, size=11, color=ink, bold=False):
    fig.text(x, y, s, fontsize=size, color=color, weight="bold" if bold else "normal", va="center")

text(.045,.918,"1541   |   光生成とWLの境界をどこまで広げるか",20,ink,True)
text(.045,.849,"3層構造の入力点検     /     位置と計算規模の概算。キャリア分布とメモリの実測ピークは未取得。",11,muted)
text(.045,.754,"①   直接光生成を許す領域",13,ink,True)
text(.045,.703,"上面から下地へ。各区間の幅は模式的に表示。",10,muted)
a=fig.add_axes([.115,.523,.383,.13])
a.set(xlim=(0,4),ylim=(0,2.2))
for j,s in enumerate(["キャップ","活性部","バッファ","n-GaN・裏面"]):
    a.text(j+.5,2.05,s,ha="center",va="bottom",fontsize=10)
    for i in range(2):
        active = i or j<2
        color = (red if i else teal) if active else "#E6EDF2"
        a.barh(i+.5,.98,left=j+.01,height=.8,color=color)
        a.text(j+.5,i+.5,"指定可" if active else "生成 0",ha="center",va="center",
               color="white" if active else ink,fontsize=10)
for i,s in enumerate(["修正後","修正前"]):
    a.text(-.07,i+.5,s,ha="right",va="center",fontsize=10)
a.axis("off")
text(.045,.43,"②   WLを横切る量子領域の幅",13,ink,True)
text(.045,.378,"x、y 共通。灰色は旧設定で量子領域から外れた部分。",10,muted)
a=fig.add_axes([.115,.20,.383,.129])
a.set(xlim=(-23,23),ylim=(0,2),xticks=[-23,0,23],yticks=[])
for i,(half,col,label) in enumerate([(box["x"][1],teal,"46 nm   面内周期に一致"),(20.5,red,"41 nm   両端が各2.5 nm不足")]):
    a.barh(i+.5,46,left=-23,height=.8,color="#D5DFE8")
    a.barh(i+.5,2*half,left=-half,height=.8,color=col)
    a.text(0,i+.5,label,ha="center",va="center",color="white",fontsize=10)
    a.text(-23.7,i+.5,["修正後","修正前"][i],ha="right",va="center",fontsize=10)
a.spines[:].set_visible(False)
a.tick_params(length=0)
text(.547,.754,"③   準位数と波動関数の容量",13,ink,True)
text(.547,.703,"旧格子から推定した約23万点。各固有ベクトルを1組保持。",10,muted)
a=fig.add_axes([.656,.345,.29,.3])
for i,r in enumerate(rows):
    e,h=r["bytes_e"]/2**30,r["bytes_h"]/2**30
    a.barh(i,e,color=blue,height=.54)
    a.barh(i,h,left=e,color=teal,height=.54)
    a.text(e+h+.03,i,f"{e+h:.2f} GiB",va="center",fontsize=11,weight="bold")
a.set(ylim=(-.5,2.5),xlim=(0,1.38),xticks=[],yticks=range(3),yticklabels=[f"電子{e}・正孔{h}" for e,h in pairs])
a.spines[:].set_visible(False)
a.tick_params(length=0)
text(.548,.29,"■  電子  Γ",10,blue,True)
text(.655,.29,"■  正孔  6バンド",10,teal,True)
text(.547,.225,"実行時は反復法の作業配列、行列、電位・歪み・電流の",10,muted)
text(.547,.178,"計算領域がさらに必要。24・48準位は現行の設定。",10,muted)
text(.045,.063,"旧格子  2026-12-18  Al10     |     面内 48 × 48、z 方向 100 点を仮定     |     裏面への正孔輸送と再結合は引き続き許容",10,muted)
(out/"visualize").mkdir(exist_ok=True)
fig.savefig(out/"visualize/input_check.png",dpi=125)
plt.close(fig)
print(shape, [round((r["bytes_e"]+r["bytes_h"])/2**30, 3) for r in rows])
