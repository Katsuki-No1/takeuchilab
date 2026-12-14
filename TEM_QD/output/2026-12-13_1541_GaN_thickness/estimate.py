"""1541の手動測定点と既存の縦周期から平坦部のGaN厚を算出する。"""
from pathlib import Path
import csv, hashlib, json, math, statistics as st
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager, FontProperties

out = Path(__file__).resolve().parent
figdir = out/"visualize"
figdir.mkdir(exist_ok=True)
source = Path("/mnt/c/Users/clann/Downloads/TEM層厚_計測と集計 (2).csv")
base = Path("/mnt/c/Users/clann/Documents/takeuchi_lab/学会/学会data/InGaNQD(2025)/InGaN QD TEM/1541")
ref = out.parent/"2026-12-03_AlGaN_EDS_width/measurement.json"
sha = lambda f: hashlib.sha256(f.read_bytes()).hexdigest()
old = next(s for s in json.loads(ref.read_text())["samples"] if s["settings"]["sample"]=="1541")
spacings = old["summary"]["interband_center_spacing_nm"]
pitch = st.median(spacings)
rows = list(csv.DictReader(source.read_text(encoding="utf-8-sig").splitlines()))
pts = [r for r in rows if r["記録種別"]=="計測点"]
assert len(pts)==12 and all(r["試料"]=="1541" for r in pts)
images=[]
for h in dict.fromkeys(r["SHA256"] for r in pts):
    group = [r for r in pts if r["SHA256"]==h]
    r = group[0]
    path = next(p for p in base.rglob(r["ファイル名"]) if sha(p)==h)
    def xy(t, end, prefix=""):
        return [float(t[prefix+end+v+"_px"]) for v in "xy"]
    def ends(t,prefix=""):
        return [xy(t,end,prefix) for end in ("始点","終点")]
    bar = ends(r,"バー")
    unit = float(r["バー_nm"])/math.dist(*bar)
    points=[]
    for t in group:
        assert ends(t,"バー")==bar and t["寸法"]==r["寸法"]
        segment=ends(t)
        length=math.dist(*segment)*unit
        assert math.isclose(length,float(t["長さ_nm"]),abs_tol=1e-10)
        points.append(dict(id=int(t["番号"]),xy=segment,nm=length))
    vals = [p["nm"] for p in points]
    images.append(dict(path=str(path),sha256=h,kind=r["寸法"],bar_xy=bar,
                       bar_nm=float(r["バー_nm"]),nm_per_px=unit,points=points,
                       mean_nm=st.mean(vals),sd_nm=st.stdev(vals)))
wls=[i for i in images if i["kind"]=="WL"]
al,=[i for i in images if i["kind"]=="AlGaN"]
assert len(wls)==3 and al["sha256"]==old["source_sha256"]
wl=st.mean(i["mean_nm"] for i in wls)
a=al["mean_nm"]
for r in rows:
    if r["記録種別"]=="試料平均":
        assert math.isclose({"WL":wl,"AlGaN":a}[r["寸法"]],float(r["平均_nm"]))
gan=pitch-wl-a
bands=sorted([sorted(p["xy"],key=lambda q:q[1]) for p in al["points"]],key=lambda z:z[0][1])
gaps=[(nxt[0][1]-prev[1][1])*al["nm_per_px"] for prev,nxt in zip(bands,bands[1:])]
cross=[v-wl for v in gaps]
data=dict(sample=1541,source=str(source),source_sha256=sha(source),images=images,
          reference=str(ref),reference_sha256=sha(ref),center_spacings_nm=spacings,
          median_pitch_nm=pitch,WL_nm=wl,WL_image_SD_nm=st.stdev(i["mean_nm"] for i in wls),
          AlGaN_nm=a,GaN_nm=gan,manual_gaps_y_nm=gaps,gap_minus_WL_nm=cross,
          mean_gap_minus_WL_nm=st.mean(cross),previous_Al_FWHM_nm=old["summary"]["full_strip_mean_fwhm_nm"])
(out/"measurement.json").write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n")
print({k:v for k,v in data.items() if k.endswith("_nm")})
font="/mnt/c/Windows/Fonts/meiryo.ttc"
fontManager.addfont(font)
plt.rcParams.update({"font.family":FontProperties(fname=font).get_name(),"text.color":"#143747"})
fig=plt.figure(figsize=(12,9),facecolor="#f6f9fb")
fig.text(.045,.95,"1541    平坦部の GaN 厚",size=20,weight="bold")
fig.text(.955,.95,f"差し引き推定    {gan:.2f} nm",size=19,weight="bold",color="#0963a1",ha="right")
fig.text(.045,.903,"WL  ·  3画像の平均を等重みで集計。印は指定した測定線、白線は校正バー。",size=11)
def raw(rect,d,color):
    ax=fig.add_axes(rect)
    im=Image.open(d["path"]).convert("RGB")
    w,h=im.size
    ax.imshow(im,extent=[0,w,h,0],interpolation="nearest")
    ax.axis("off")
    ax.plot(*zip(*d["bar_xy"]),color="white",lw=1.6,marker="|",ms=6)
    for pt in d["points"]:
        ax.plot(*zip(*pt["xy"]),color=color,marker="_",ms=6,lw=1.6)
        x,y=pt["xy"][0]
        ax.text(x+w*.026,y,str(pt["id"]),color=color,fontsize=9,va="center",
                bbox=dict(boxstyle="round,pad=.08",fc="#0c2030",ec="none",alpha=.85))
    ax.set(xlim=(0,w),ylim=(h,0))
    return ax
for i,d in enumerate(wls):
    center=.19+i*.31
    raw([center-.14,.529,.28,.355],d,"#45ffe0")
    fig.text(center,.497,f'WL {i+1}    {len(d["points"])}点   /   平均 {d["mean_nm"]:.3f} nm',ha="center",size=11,weight="bold")
    fig.text(center,.468,"   ".join(f'#{p["id"]}  {p["nm"]:.2f}' for p in d["points"])+" nm",ha="center",size=9)
fig.text(.045,.414,"Al マップ  ·  1画像の4本を平均",weight="bold",size=12)
ax=raw([.045,.067,.392,.329],al,"#ffcc62")
for y1,y2,g in zip(bands,bands[1:],gaps):
    y,z=y1[1][1],y2[0][1]
    ax.plot([208,208],[y,z],lw=1.4,marker="_",ms=7,color="white")
    ax.text(226,(y+z)/2,f"間隔  {g:.2f} nm",va="center",color="white",size=9)
fig.text(.045,.036,"白い縦線は隣り合うAl帯の端の y 座標差。",size=9)
fig.text(.48,.414,"1周期の内訳  ·  平坦部を仮定",weight="bold",size=12)
fig.text(.48,.367,f"既存の周期   {pitch:.3f} nm    （Al帯の中心間隔の中央値）",size=10.5)
ax=fig.add_axes([.48,.258,.475,.085])
ax.set(xlim=(0,pitch),ylim=(0,1));ax.axis("off")
x=0
for name,v,c in [("AlGaN",a,"#875509"),("WL",wl,"#057664"),("GaN",gan,"#0963a1")]:
    ax.barh(.5,v,height=1,left=x,color=c,edgecolor="white")
    ax.text(x+v/2,.5,f"{name}\n{v:.3f}",va="center",ha="center",color="white",weight="bold",size=11)
    x+=v
fig.text(.48,.209,f"GaN  =  {pitch:.3f} − {a:.3f} − {wl:.3f}  ≈  {gan:.2f} nm",size=13,weight="bold")
fig.text(.48,.151,"同じAlマップでの照合",size=11,weight="bold")
fig.text(.48,.108,f"帯間の平均 {st.mean(gaps):.3f} − WL {wl:.3f}  ≈  {st.mean(cross):.2f} nm",size=11)
fig.text(.48,.043,"両方の計算が同じAl像を使用。界面の選び方による\n系統差は残り、GaNの直接測定値とは区別する。",size=9,color="#475968")
fig.savefig(figdir/"GaN.png",dpi=130)
