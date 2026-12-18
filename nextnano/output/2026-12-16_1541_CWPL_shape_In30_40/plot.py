"""Reproduce all comparisons from summary.json, plot_data.npz and the measured pairs."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt,font_manager as fm
from matplotlib.colors import LogNorm
from matplotlib.ticker import MaxNLocator
p=Path(__file__).resolve().parent
v=p/"visualize"
v.mkdir(exist_ok=True)
s=json.loads((p/"summary.json").read_text())
spec=json.loads((p.parents[1]/"input"/p.name/"variants.json").read_text())
runs=s["runs"]
xs=[30,35,40]
prev={r["In_percent"]:r for r in s["prior"]}
a=np.load(p/"plot_data.npz")
tem=spec["TEM_rows"]
target=s["cwpl"]["peak_nm"]
targetE=s["cwpl"]["eV_from_peak_nm"]
minimum=min(t["H"] for t in tem)
ink="#133044"
slate="#516C84"
blue="#185FA1"
red="#B33C21"
amber="#A07229"
jade="#00786C"
for path in ["/mnt/c/Windows/Fonts/meiryo.ttc","/mnt/c/Windows/Fonts/meiryob.ttc"]:
    if Path(path).exists():
        fm.fontManager.addfont(path)
plt.rcParams.update({"font.family":"Meiryo","text.color":ink,"axes.labelcolor":ink,
    "axes.spines.left":False,"axes.spines.bottom":False,"axes.spines.top":False,"axes.spines.right":False,
    "font.size":11,"xtick.color":slate,"ytick.color":slate,"axes.axisbelow":True,
    "axes.titleweight":"bold","axes.titlelocation":"left","axes.titlepad":15,"axes.unicode_minus":False,
    "xtick.major.size":0,"ytick.major.size":0})
def head(fig,title,sub):
    fig.text(.052,.947,title,fontsize=17,weight="bold",va="top")
    fig.text(.052,.875,sub,color=slate,fontsize=10.6,va="top")
def finish(fig,name):
    fig.savefig(v/(name+".png"),facecolor="white",dpi=150)
    plt.close(fig)
def row(c,n):
    return runs[f"Q{c}_r{n}"]
def points(c):
    return [r for k,r in runs.items() if k.startswith(f"Q{c}_h") or k==f"Q{c}_r34"]
def closest(c):
    return min(points(c),key=lambda r:abs(r["delta_nm"]))
def overview():
    fig,(g,k)=plt.subplots(1,2,figsize=(13,6.4),gridspec_kw={"width_ratios":[1.15,1]})
    fig.subplots_adjust(left=.081,right=.972,bottom=.22,top=.71,wspace=.26)
    head(fig,"試料1541    /    30%ではTEMの小さいQDで実測ピークに近づく",
         "nextnano++    25 K    •    WL   In 10%・1.0 nm    •    AlGaN   Al 10%    •    同じ材料条件で形状を比較")
    g.set_title("形状による最低遷移候補の変化",fontsize=13)
    g.set_xticks([0,1,2],["従来の代表点\nH = 5.805","同じ点の高さを再解釈\nH = 4.805","TEMの最小全高\nH = 3.263"],fontsize=9)
    g.set_ylabel("波長 (nm)")
    g.set_xlim(-.3,2.52)
    g.set_ylim(462,899)
    g.grid(axis="y",color="#DFE7ED")
    g.axhline(target,ls=(0,(5,3)),color=red,lw=1.5)
    g.text(-.22,525,"CWPL  514.8 nm",fontsize=10,color=red,weight="bold")
    for c,col in zip(xs,[jade,blue,slate]):
        ys=[r["wavelength_nm"] for r in [prev[c],row(c,6),row(c,34)]]
        g.plot([0,1,2],ys,color=col,marker="o",ms=7,lw=2)
        for j,y in enumerate(ys):
            label=(f"{c}%   " if j==0 else "")+f"{y:.1f}"
            if j==2:
                g.annotate(label,(j,y),xytext=(9,0),textcoords="offset points",color=col,va="center",fontsize=10.5,weight="bold",bbox=dict(facecolor="white",edgecolor="none",pad=1))
            else:
                g.annotate(label,(j,y),xytext=(0,8),textcoords="offset points",ha="center",fontsize=10,weight="bold",color=col)
    k.set_title("TEMで測定した直径と高さの組  (39点)",fontsize=13)
    k.set_xlim(8,42)
    k.set_ylim(2.6,7.1)
    k.set_ylabel("TEMの高さ H (nm)")
    k.set_xlabel("直径 D (nm)",labelpad=8)
    k.grid(axis="y",color="#DFE7ED")
    k.axhline(minimum,color=jade,ls=":",lw=1)
    for group,marker,col in [("10nm","o",slate),("5nm","^","#946A9F")]:
        rows=[t for t in tem if t["group"]==group]
        k.scatter([r["D"] for r in rows],[r["H"] for r in rows],s=38,marker=marker,color=col,
                  label=f'{group}群  {len(rows)}点',alpha=.82)
    for ln,label,shift,col in [(6,"代表点",(16,19),blue),(34,"最小全高",(21,-13),jade)]:
        t=next(u for u in tem if u["line"]==ln)
        k.scatter(t["D"],t["H"],s=175,edgecolor=col,lw=2,facecolor="none")
        k.annotate(label,(t["D"],t["H"]),xytext=shift,textcoords="offset points",weight="bold",
                   fontsize=10,color=col,bbox=dict(facecolor="white",edgecolor="none",alpha=.85,pad=1))
    k.legend(loc="lower right",frameon=True,edgecolor="white",fontsize=9)
    fig.text(.052,.088,"H はWLを含む全高 (nm)。左の直径は順に21.686、21.686、16.619 nm。右の群名はCSVの区分。",fontsize=10,color=slate)
    fig.text(.052,.043,"点は直接クーロン補正後の計算。線は同じIn組成の比較用。39点のうち2点を計算し、発光集団の重みは推定していない。",fontsize=10,color=slate)
    finish(fig,"01_measured")
def required():
    fig,(g,k)=plt.subplots(1,2,figsize=(13,6.55),gridspec_kw={"width_ratios":[1.13,1]})
    fig.subplots_adjust(left=.088,right=.973,bottom=.225,top=.718,wspace=.275)
    head(fig,"514.8 nmに合わせるための全高と、TEMの測定範囲",
         "試料1541    /    25 K    •    D = 16.619 nm    •    WL   In 10%・1.0 nm    •    各組成で高さだけを調整")
    g.set_title("固定直径での追加計算",fontsize=13)
    g.set_xlabel("WLを含む全高 H (nm)",labelpad=8)
    g.set_ylabel("計算波長 − 514.8 nm (nm)")
    low=min(r["geometry"]["height_including_WL_nm"] for c in xs for r in points(c))-.08
    g.set_xlim(low,3.56)
    g.set_ylim(min(-15,min(r["delta_nm"] for c in xs for r in points(c))-8),104)
    g.axvspan(low,minimum,color="#FFF1E5")
    g.axvline(minimum,color=slate,ls=":",lw=1.4)
    g.axhline(0,lw=1.4,ls="--",color=red)
    g.grid(axis="y",color="#CCD9E2",alpha=.6)
    g.text(low+.052,92,"TEMの最小全高を下回る範囲",color=red,fontsize=10)
    for c,col,marker in zip(xs,[jade,blue,slate],["o","s","^"]):
        pts=sorted(points(c),key=lambda r:r["geometry"]["h_nm"])
        h=[r["geometry"]["height_including_WL_nm"] for r in pts]
        dev=[r["delta_nm"] for r in pts]
        g.plot(h,dev,lw=1.25,color=col,alpha=.72)
        g.scatter(h,dev,s=56,color=col,marker=marker,edgecolors="white",lw=.6,zorder=3)
        g.annotate(f"{c}%",(minimum,row(c,34)["delta_nm"]),xytext=(8,4),textcoords="offset points",color=col,weight="bold",fontsize=10)
    k.set_title("実測ピークに最も近い計算点",fontsize=13)
    k.set_xlim(26.9,43.1)
    k.set_ylim(low-.20,3.97)
    k.set_ylabel("WLを含む全高 H (nm)")
    k.set_xlabel("QDのIn組成",labelpad=8)
    k.set_xticks(xs,[f"{c}%" for c in xs])
    k.axhspan(low-.2,minimum,color="#FFF1E5")
    k.axhline(minimum,color=slate,ls=(0,(3,2)),lw=1.5)
    k.text(34.2,minimum+.045,"TEM最小 3.263 nm",color=slate,fontsize=10,weight="bold")
    k.grid(axis="y",color="#CCD9E2",alpha=.7)
    for c,col,mark in zip(xs,[jade,blue,slate],["o","s","^"]):
        r=closest(c)
        H=r["geometry"]["height_including_WL_nm"]
        k.scatter([c],[H],color=col,s=114,marker=mark,zorder=3,edgecolor="white",lw=1)
        k.annotate(f'{H:.3f} nm\n{r["wavelength_nm"]:.2f} nm',(c,H),xytext=(0,14),
                   textcoords="offset points",color=col,weight="bold",ha="center",fontsize=10)
    fig.text(.052,.085,"右の上段は全高、下段は計算波長。淡橙の領域は今回のTEM 39点では未観測。線は計算点を結ぶ目安。",fontsize=10,color=slate)
    fig.text(.052,.043,"光学データは25 Kの1点だけを使用。最も近い寸法は数値上の候補で、測定精度や独立な予測精度を表さない。",fontsize=10,color=slate)
    finish(fig,"02_required_heights")

def check():
    fig,axes=plt.subplots(3,3,figsize=(13.3,9),sharex="row",sharey="row",gridspec_kw={"height_ratios":[1.12,1,1]})
    fig.subplots_adjust(left=.09,right=.94,bottom=.144,top=.794,hspace=.5,wspace=.14)
    head(fig,"電子と正孔の位置、光学遷移の選択を確認",
        "25 K   /   D = 16.619 nm   /   514.8 nmに最も近い各計算点。35%、40%はTEMの最小全高より低い仮想条件。")
    norm=LogNorm(vmin=1e-5,vmax=1,clip=True)
    for j,c in enumerate(xs):
        r=closest(c)
        name=r["case"]+"/"
        ax=axes[0,j]
        z=a[name+"z_axis"]
        ax.plot(z,a[name+"Ec_axis"],color=blue,lw=1.5,marker=".",ms=2.5)
        ax.plot(z,a[name+"Ev_axis"],color=jade,lw=1.5,marker=".",ms=2.5)
        for group in ("eigen_e_eV","eigen_v_eV"):
            for i,ev in reversed(r[group]):
                ax.axhline(ev,color=red if i==1 else "#B3C0C7",lw=1.3 if i==1 else .8,ls="--" if i==1 else ":")
        ax.set_title(f'In {c}%    /    全高 {r["geometry"]["height_including_WL_nm"]:.3f} nm',fontsize=11,pad=7)
        zz=a[name+"z"]
        xx=a[name+"x"]
        ax.set_xlim(zz[0],zz[-1])
        ax.set_xlabel("z (nm)",fontsize=10)
        if j==0: ax.set_ylabel("バンド端・準位 (eV)")
        ax.tick_params(labelsize=9)
        for i,(label,carrier) in enumerate([("電子 e1","electron"),("正孔 h1","hole1")],1):
            ax=axes[i,j]
            im=ax.pcolormesh(xx,zz,a[name+carrier+"_xz"],shading="flat",norm=norm,cmap="magma")
            for part,ls in [(2,"dashed"),(3,"solid"),(1,"dotted")]:
                ax.contour((xx[1:]+xx[:-1])/2,(zz[1:]+zz[:-1])/2,(a[name+"cell_ids"]==part).astype(int),
                    levels=[.5],colors="#D1F3FF",linestyles=ls,linewidths=1)
            ax.set_xlim(-20.5,20.5)
            ax.set_ylim(zz[0],zz[-1])
            ax.tick_params(labelsize=9)
            if j==0: ax.set_ylabel("z (nm)")
            if i==2: ax.set_xlabel("x (nm)",fontsize=10)
            q=r["electron"] if i==1 else r["candidates"][0]["hole"]
            ax.set_title(f'{label}   /   QD内 {q["fraction"]["QD"]*100:.1f}%   WL内 {q["fraction"]["WL"]*100:.1f}%',fontsize=9.5,pad=7)
    cb=fig.colorbar(im,cax=fig.add_axes([.951,.145,.01,.388]))
    cb.ax.tick_params(labelsize=8)
    fig.text(.052,.071,"上段は中央の伝導帯端（青）・価電子帯端（緑）と準位。赤破線は電子最低・価電子最高準位。選択幅は価電子上端から1 meV。",color=slate,fontsize=9.5)
    fig.text(.052,.034,"下2段はy積分の投影確率密度 (nm⁻²) 。共通対数色尺度。中央断面の輪郭は実線がQD、破線がWL、点線がAlGaN。縦横の縮尺は異なる。",color=slate,fontsize=9.5)
    finish(fig,"03_states")

if __name__=="__main__":
    overview()
    if all(len(points(c))>1 for c in xs):
        required()
        check()
