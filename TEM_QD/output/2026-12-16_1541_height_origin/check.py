"""Check original TEM coordinate references without redefining any interfaces."""
from pathlib import Path
from PIL import Image
import numpy as np
import json,hashlib,csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
OUT=Path(__file__).resolve().parent
folder=Path("/mnt/c/Users/clann/Documents/takeuchi_lab/学会/学会data/InGaNQD(2025)/InGaN QD TEM/1541/dm3+tif")
source=OUT.parents[1]/"量子ドットのTEM解析/1541_10nm_5nm_Jun.csv"
rows=list(csv.reader(source.open(encoding="utf-8-sig")))
data=dict(source=str(source.relative_to(OUT.parents[2])),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),examples=[])
arrs={}
for f in ["meiryo.ttc","meiryob.ttc"]:
    name="/mnt/c/Windows/Fonts/"+f
    fm.fontManager.addfont(name)
plt.rcParams.update({"font.family":fm.FontProperties(fname=name).get_name(),"font.size":10})
fig,axes=plt.subplots(2,1,figsize=(11,8))
fig.subplots_adjust(top=.84,bottom=.14,left=.085,right=.945,hspace=.48)
fig.text(.055,.95,"試料1541    /    TEMで記録された高さの起点を確認",fontsize=16,color="#142F48")
fig.text(.055,.90,"シアンはCSVの底辺、黄は頂点の高さ。白破線は底辺から1.0 nm上の位置を示す仮想線。",color="#3F5B70")
for ax,line in zip(axes,[6,34]):
    rec=rows[line-1]
    p=folder/rec[2]
    im=Image.open(p)
    assert im.mode=="P"
    pixels=np.asarray(im.convert("RGB"))
    x0,yb,d,h=map(float,rec[3:7])
    D,H=map(float,rec[9:11])
    xmin=max(0,int(x0-440))
    xmax=min(im.width,int(x0+440))
    ymin=int(yb-210)
    ymax=int(yb+70)
    roi=pixels[ymin:ymax,xmin:xmax]
    arrs[str(line)]=roi
    top=yb-h
    wl=yb-h/H
    ax.imshow(roi,extent=(xmin-.5,xmax-.5,ymax-.5,ymin-.5),interpolation="nearest")
    ax.plot([x0-d/2,x0+d/2],[yb,yb],lw=1.3,color="#27EBFF")
    ax.plot([x0-d/2,x0+d/2],[wl,wl],lw=1,color="white",ls=(0,(5,4)))
    ax.plot([x0-30,x0+30],[top,top],lw=1.6,color="#FFD34B")
    ax.set_title(f"{line}行目   {rec[1]}    /    D = {D:.3f} nm     H = {H:.3f} nm      {rec[2]}",loc="left",pad=8,fontsize=10)
    ax.set_ylabel("y (px)")
    ax.set_xlabel("x (px)")
    ax.tick_params(labelsize=8)
    data["examples"].append(dict(line=line,source=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
        row=rec,window_xyxy=[xmin,ymin,xmax,ymax],ybase=yb,top=top,hypothetical_wl_top=wl,
        img_shape=list(pixels.shape)))
fig.text(.055,.04,"上左を原点として原画像を表示。界面の検出やコントラスト補正は行っていない。白破線は組成の境界を測定したものではない。",fontsize=9,color="#3F5B70")
(OUT/"visualize").mkdir(exist_ok=True)
(OUT/"measurement.json").write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n")
np.savez_compressed(OUT/"windows.npz",**arrs)
fig.savefig(OUT/"visualize/01_base.png",dpi=135)
