from pathlib import Path
import hashlib, json, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
O=Path(__file__).resolve().parent
R=O.parents[2]
V=O/"visualize"
V.mkdir(exist_ok=True)
ff=Path("/mnt/c/Windows/Fonts/meiryo.ttc")
if ff.exists():
    fm.fontManager.addfont(str(ff))
    plt.rcParams["font.family"]=fm.FontProperties(fname=ff).get_name()
plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,"axes.titlelocation":"left","axes.titlepad":7,
  "axes.edgecolor":"#8190a2","text.color":"#12334a","axes.labelcolor":"#2b445a","axes.unicode_minus":False,
  "xtick.color":"#365069","ytick.color":"#365069","legend.frameon":False,"legend.fontsize":9})
blue,red,teal,grey,ink="#186eae","#b74520","#00836e","#788797","#12334a"
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def write(name,obj): (O/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+"\n")

src=R/"TEM_QD/量子ドットのTEM解析/1541_10nm_5nm_Jun.csv"
al=O.parent/"2026-12-03_AlGaN_EDS_width/measurement.json"
a=json.loads(al.read_text())["samples"][0]
assert str(a["settings"]["sample"])=="1541"
p_al=np.median(a["summary"]["interband_center_spacing_nm"])
out={"source":str(src.relative_to(R)),"sha256":sha(src),"al_sha256":sha(al),"al_median":p_al,"fields":[]}
by={}
with src.open(encoding="utf-8-sig") as f:
    for ln,v in enumerate(csv.reader(f),1):
        if ln==1 or not v[1]:continue
        if v[15]:group=v[15]
        by.setdefault((group,v[2]),[]).append(dict(row=ln,ID=v[1],x=float(v[7]),y=float(v[8]),D=float(v[9]),h=float(v[10])))
assert len(by)==8 and sum(map(len,by.values()))==39
fig=plt.figure(figsize=(13,10))
g=fig.add_gridspec(3,4,left=.073,right=.97,top=.87,bottom=.106,hspace=.58,wspace=.28,height_ratios=[1,1,1.17])
for i,((group,name),pts) in enumerate(by.items()):
    ax=fig.add_subplot(g[i//4,i%4])
    pts.sort(key=lambda p:p["y"])
    y=np.array([p["y"] for p in pts])
    cuts=np.sort(np.argsort(np.diff(y))[-2:]+1)
    bands=np.split(y,cuts)
    med=np.array([np.median(x) for x in bands])
    thresholds=(y[cuts-1]+y[cuts])/2
    for pt in pts:
        pt["band"]=int(np.searchsorted(thresholds,pt["y"]))+1
        ax.scatter(pt["x"],pt["y"]-y.min(),color=(blue,teal,red)[pt["band"]-1],s=30)
        ax.annotate(str(pt["row"]),(pt["x"],pt["y"]-y.min()),xytext=(4,3 if pt["row"]%2 else -10),textcoords="offset points",fontsize=7.5)
    for j,v in enumerate(med):ax.axhline(v-y.min(),c=(blue,teal,red)[j],lw=.85)
    for v in thresholds:ax.axhline(v-y.min(),c=grey,lw=.8,ls="--")
    ax.set(xlim=(0,110),ylim=(27,-4),xticks=[0,50,100],yticks=[0,10,20],
           title=f"{i+1}   {group}   |   {len(y)}点   |   {(med[2]-med[0])/2:.2f} nm")
    if i%4==0:ax.set_ylabel("画像内の相対 y (nm)")
    if i>=4:ax.set_xlabel("x (nm)")
    out["fields"].append(dict(group=group,image=name,points=pts,y_origin=y.min(),cuts_y=thresholds.tolist(),
        center_y=med.tolist(),spacings_nm=np.diff(med).tolist(),pitch_nm=(med[2]-med[0])/2,
        largest_within_gap=max([0.]+[float(t) for u in bands for t in np.diff(u)]),
        smallest_dividing_gap=float(np.min(np.diff(y)[cuts-1]))))
ax=fig.add_subplot(g[2,:2])
vals=np.array([d["pitch_nm"] for d in out["fields"]])
for i,d in enumerate(out["fields"]):
    ax.plot([i+1]*2,d["spacings_nm"],c=grey,lw=1.15,marker=".",ms=8)
    ax.scatter(i+1,d["pitch_nm"],color=blue if i<5 else teal,marker="D",s=38,zorder=3)
ax.axhline(p_al,c=ink,ls="--",label=f"Al像  {p_al:.3f}")
ax.axhline(12.8701972244,c=red,ls=":",label="既存セル  12.870")
ax.set(title="A   各画像の隣接2間隔とその平均（ひし形）",xticks=range(1,9),xlabel="上段の画像番号",ylabel="間隔 (nm)",ylim=(7,14.8))
ax.legend(loc="upper left",ncol=2)
ax=fig.add_subplot(g[2,2:])
for i,d in enumerate(out["fields"]):
    for p in d["points"]:
        ax.scatter(p["D"],p["h"],s=28,color=blue if i<5 else teal)
cap=p_al-a["summary"]["full_strip_mean_fwhm_nm"]-1.9
ax.axhline(cap,color=red,ls="--",label=f"WL上の残り  {cap:.3f} nm")
ax.axhline(7.1,color=ink,ls=":",label="既存セル  7.10 nm")
ax.set(title="B   同じ39点の直径と高さ",xlabel="直径 (nm)",ylabel="高さ (nm)",ylim=(1.4,8.8))
ax.legend(loc="upper left",ncol=2)
fig.text(.056,.954,"1541    |    断面TEMの底辺座標と縦周期の照合",fontsize=18)
fig.text(.056,.91,"上2段は元のCSVの行番号と底辺座標。画像ごとに y の二つの最大間隔で3段に分ける。破線は境界、実線は各段の中央値。",fontsize=10)
fig.text(.056,.026,"元画像群は 10nm（青、26点）と 5nm（緑、13点）。傾き補正、外れ値除去なし。B は全高さをWL上に置く仮定で重なりを点検。",fontsize=9)
fig.savefig(V/"pitch.png",dpi=140)
out.update(median_image_pitch=float(np.median(vals)),median_by_group=[np.median(vals[:5]),np.median(vals[5:])],
           assumed_WL=1.90,nominal_cap_nm=cap,prior_cap_nm=7.10,prior_pitch_nm=12.8701972244)
write("pitch.json",out)
for d in out["fields"]:print(d["image"],d["spacings_nm"],d["pitch_nm"])
print(out["median_image_pitch"],out["median_by_group"],max(d["largest_within_gap"] for d in out["fields"]),min(d["smallest_dividing_gap"] for d in out["fields"]))
