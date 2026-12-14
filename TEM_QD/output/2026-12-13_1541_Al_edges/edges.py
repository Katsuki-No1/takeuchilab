from pathlib import Path
import sys, json, hashlib, statistics as st
from dataclasses import asdict, replace
import numpy as np
from PIL import Image
out = Path(__file__).resolve().parent
past = out.parent/"2026-12-03_AlGaN_EDS_width"
sys.path.insert(0, str(past))
from measure_al_bands import widths, SETTINGS
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
old = json.loads((past/"measurement.json").read_text())["samples"][0]
record = out.parent/"2026-12-13_1541_GaN_thickness"/"measurement.json"
est = json.loads(record.read_text())
al, = [d for d in est["images"] if d["kind"]=="AlGaN"]
img = Path(al["path"])
assert sha(img)==al["sha256"]==old["source_sha256"]
rgb = np.array(Image.open(img).convert("RGB"))
s = SETTINGS[0]
assert s.sample == "1541" and s.channel == 2
manual = sorted(al["points"], key=lambda p:p["xy"][0][1])
unit = al["nm_per_px"]
near = replace(s,valley_windows=s.valley_windows[:-1]+((478,495),))
# Pixel centres in the canvas lie at index+0.5. Keep all comparisons in row-index coordinates.
def analyze(x0,x1):
    profile = rgb[:,x0:x1,2].mean(axis=1)
    bands = widths(profile,near if x0<124 else s,unit)
    for b,p in zip(bands,manual):
        ends = sorted(v[1]-.5 for v in p["xy"])
        b["manual"] = p
        b["manual_rows"] = ends
        values = np.interp(ends, np.arange(len(profile)), profile)
        b["manual_blue"] = values.tolist()
        b["manual_relative_to_peak"] = ((values-b["baseline_level"])/(b["peak_level"]-b["baseline_level"])).tolist()
        low,high = b["edge_rows_px"]
        b["extension_top_and_bottom_nm"] = [(low-ends[0])*unit,(ends[1]-high)*unit]
    return dict(x_range=[x0,x1],profile=profile.tolist(),bands=bands,
                mean_nm=st.mean(b["apparent_fwhm_nm"] for b in bands))
# All hand-drawn lines lie within x = 103..117. Avoid the bottom left text and the Al legend.
local=analyze(80,140)
main=analyze(130,650)
assert np.allclose(main["profile"],old["profiles"]["full"]["signal_by_row"])
test=analyze(90,130)
summary=dict(manual_mean_nm=al["mean_nm"],local_fwhm_mean_nm=local["mean_nm"],
             narrow_check_nm=test["mean_nm"],original_fwhm_common_scale_nm=main["mean_nm"],
             original_fwhm_nm=old["summary"]["full_strip_mean_fwhm_nm"],scale_nm_per_px=unit,
             period_nm=est["median_pitch_nm"],wl_nm=est["WL_nm"])
summary["GaN_with_previous_Al_nm"]=summary["period_nm"]-summary["wl_nm"]-summary["original_fwhm_nm"]
print(summary)
for case in [local,test]:
    for b in case["bands"]:
        print(b["band_from_image_top"], round(b["apparent_fwhm_nm"],3), np.round(b["manual_relative_to_peak"],2),np.round(b["extension_top_and_bottom_nm"],2),b["valley_rows_px"])
result = dict(summary=summary,source=str(img),sha256=sha(img),manual_source=str(record),
              source_sha=sha(record),settings=asdict(s),local_settings=asdict(near),local=local,check=test,central=main,
              original_calibration=old["calibration"],manual_bar_xy=al["bar_xy"],manual_bar_nm=al["bar_nm"])
(out/"comparison.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
from matplotlib.font_manager import fontManager, FontProperties
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
for name in ["meiryo","meiryob"]:
    fontManager.addfont("/mnt/c/Windows/Fonts/"+name+".ttc")
plt.rcParams.update({"font.family":FontProperties(fname="/mnt/c/Windows/Fonts/meiryo.ttc").get_name(),
                     "text.color":"#183449","axes.labelcolor":"#3f5467","xtick.color":"#3f5467","ytick.color":"#3f5467"})
ink="#183449"; ochre="#ce5219"; teal="#00796c"; gold="#ffd05f"
f=plt.figure(figsize=(12,8.3),facecolor="#f7fafb")
tx=f.text
tx(.039,.94,"1541   |   手動で選んだ境界は、Al信号のどこか",weight="bold",size=18)
tx(.04,.892,"AlのEDS表示画像から横方向に平均した青色信号を比較。強度の割合はAl組成を表さない。",size=11)
ax=f.add_axes([.04,.50,.405,.313])
ax.imshow(rgb,interpolation="nearest")
for x0,x1,col in [(130,650,"#c9defc"),(80,140,"#3ffad8")]:
    ax.add_patch(Rectangle((x0-.5,-.5),x1-x0,495,fill=False,edgecolor=col,lw=1.3))
for p in manual:
    xy=np.array(p["xy"])-.5
    ax.plot(*xy.T,color=gold,lw=2,marker="_",ms=6)
ax.axis("off")
tx(.04,.835,"測定位置    黄線は手動の4本",size=11,weight="bold")
tx(.04,.465,"緑枠   手動線周辺  x = 80–139 px",color=teal,size=10)
tx(.04,.432,"白枠   従来の中央部  x = 130–649 px",size=10)
tx(.04,.369,"4本の平均幅",size=12,weight="bold")
for j,(title,v,col) in enumerate([("手動",al["mean_nm"],ochre),("周辺の半値幅",local["mean_nm"],teal),("従来の半値幅",summary["original_fwhm_nm"],ink)]):
    y=.304-j*.064
    tx(.04,y,title,size=10,color=col)
    f.add_artist(Rectangle((.153,y-.004),v*.042,.025,transform=f.transFigure,color=col))
    tx(.36,y,f"{v:.2f} nm",size=11,color=col,weight="bold")
tx(.04,.092,"手動の端点8個はすべて半値の外側。",weight="bold",size=11)
tx(.04,.054,"近傍の信号はピーク高の約13–38%（背景差し引き後）。",size=9.5)
tx(.489,.835,"手動線周辺のプロファイル  |  画像の上から順に表示",size=11,weight="bold")
ax=f.add_axes([.52,.144,.275,.66])
ax.set(ylim=(495,-.5),xlim=(0,155),ylabel="画像の行  y（px）",xlabel="青チャネルの行平均（表示値）")
ax.spines[["top","right"]].set_visible(False)
ax.spines[["left","bottom"]].set_color("#a2b5c0")
for (a,b) in near.peak_windows:ax.axhspan(a-.5,b-.5,color="#fff4d7",lw=0)
for (a,b) in near.valley_windows:ax.axhspan(a-.5,b-.5,color="#e5ebf0",lw=0)
for group,c,alpha in [(main,"#8298b0",.85),(local,ink,1)]:
    ax.plot(group["profile"][:495],range(495),color=c,lw=1.1,alpha=alpha)
ax.set_xlim(0,max(local["profile"][:495])*1.17)
for b in local["bands"]:
    top,bottom=b["edge_rows_px"]
    ymid=(top+bottom)/2
    half=b["half_height_level"]
    ax.plot([half,half],[top,bottom],lw=2,marker="o",ms=5,color=teal)
    ax.scatter(b["manual_blue"],b["manual_rows"],color=ochre,edgecolor="white",s=42,zorder=5)
    ax.scatter([b["peak_level"]],[b["peak_row_px"]],color=ink,marker="^",s=35)
    ax.scatter(b["valley_levels"],b["valley_rows_px"],marker="v",s=25,color=ink)
    yy=.804-.66*ymid/495
    tx(.81,yy+.039,"上から"+str(b["band_from_image_top"])+"本目",size=9.5,weight="bold")
    tx(.81,yy+.005,"● 手動  "+format(b["manual"]["nm"],".2f")+" nm",size=10,color=ochre)
    tx(.81,yy-.028,"● 半値  "+format(b["apparent_fwhm_nm"],".2f")+" nm",size=10,color=teal)
    a1,a2=b["manual_relative_to_peak"]
    tx(.81,yy-.059,f"端点   {a1:.0%}  /  {a2:.0%}",size=9)
tx(.489,.054,"紺は手動線周辺、灰は中央部。薄黄で山（▲）、薄灰で谷（▼）を探索。",size=9)
(out/"visualize").mkdir(exist_ok=True)
f.savefig(out/"visualize"/"edges.png",dpi=135)
