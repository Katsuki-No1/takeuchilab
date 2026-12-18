"""Reproduce the 25 K comparison and selection diagnostics from the consolidated outputs."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt, font_manager as fm
from matplotlib.colors import LogNorm
from matplotlib.ticker import PercentFormatter

OUT=Path(__file__).resolve().parent
V=OUT/"visualize"
V.mkdir(exist_ok=True)
data=json.loads((OUT/"summary.json").read_text())
records=data["results"]
arrays=np.load(OUT/"plot_data.npz")
target=data["cwpl"]["peak_eV"]
def a(r, k):
    return arrays[r["case"]+"/"+k]

for f in ("meiryo.ttc","meiryob.ttc"):
    path=Path("/mnt/c/Windows/Fonts")/f
    if path.exists():
        fm.fontManager.addfont(str(path))
        if f=="meiryo.ttc":
            plt.rcParams["font.family"]=fm.FontProperties(fname=path).get_name()
ink="#162E45"
blue="#1262A0"
orange="#AB4814"
teal="#01756E"
muted="#52667A"
plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,
    "axes.spines.left":False,"axes.spines.bottom":False,"axes.unicode_minus":False,
    "text.color":ink,"axes.labelcolor":ink,"axes.titleweight":"bold","axes.titlepad":14,
    "axes.titlelocation":"left","xtick.color":muted,"ytick.color":muted,
    "axes.axisbelow":True,"font.size":11,"xtick.major.size":0,"ytick.major.size":0})
def header(fig,title):
    fig.text(.055,.953,title,fontsize=17,weight="bold",va="top")
    fig.text(.055,.894,"試料1541   /   25 K    •    WL   In 10%・1.0 nm    •    QD   直径 21.686 nm・突出高さ 4.805 nm    •    AlGaN   Al 10%",fontsize=10.5,color=muted,va="top")
def finish(fig,name):
    fig.savefig(V/name,dpi=160,facecolor="white")
    plt.close(fig)
def grid(ax):
    ax.grid(axis="y",color="#DDE7ED",linewidth=.8)
x=np.array([r["In_percent"] for r in records])
def overview():
    fig,(left,right)=plt.subplots(1,2,figsize=(12.2,6.45),gridspec_kw={"width_ratios":[1.17,1]})
    fig.subplots_adjust(left=.09,right=.975,top=.72,bottom=.215,wspace=.23)
    header(fig,"QDのIn組成を上げると、最低遷移候補は長波長側に移る")
    left.set_title("最低遷移候補とCWPLピーク")
    for ax in (left,right):
        grid(ax)
        ax.set_xlim(27.2,42.8)
        ax.set_xticks(x,labels=[str(v)+"%" for v in x])
        ax.set_xlabel("QDのIn組成",labelpad=8)
    left.set_ylabel("エネルギー (eV)")
    left.axhline(target,ls=(0,(5,3)),color=orange,lw=1.7)
    left.text(27.6,target+.022,"CWPL実測   2.408 eV  (514.8 nm)",color=orange,weight="bold",fontsize=10)
    raw=np.array([r["raw_eV"] for r in records])
    corr=np.array([r["photon_eV"] for r in records])
    left.set_ylim(corr.min()-.17,target+.125)
    left.plot(x,raw,"o",markeredgecolor=muted,markerfacecolor="white",mew=1.6,ms=7)
    left.plot(x,corr,"o-",color=blue,ms=8,lw=2)
    for i,r in enumerate(records):
        left.annotate(f"{corr[i]:.3f} eV",(x[i],raw[i]),xytext=(0,10),textcoords="offset points",ha="center",color=blue,weight="bold")
        left.annotate(f'{r["wavelength_nm"]:.1f} nm',(x[i],corr[i]),xytext=(0,-19),textcoords="offset points",ha="center",color=blue,fontsize=10)
    right.set_title("正孔基底状態の存在確率")
    base=np.zeros(len(x))
    for part,col,label in [("QD",teal,"QD"),("WL","#FFC877","WL"),("AlGaN","#8396AC","AlGaN"),("GaN","#CDD8E5","GaN")]:
        values=np.array([r["candidates"][0]["hole"]["fraction"][part] for r in records])
        right.bar(x,values,bottom=base,width=3.05,color=col,label=label)
        if part in ("QD","WL"):
            for xx,b,v in zip(x,base,values):
                right.text(xx,b+v/2,f"{part}\n{100*v:.1f}%",ha="center",va="center",color=("white" if part=="QD" else ink),weight="bold",fontsize=10.5)
        base+=values
    right.yaxis.set_major_formatter(PercentFormatter(1,0))
    right.set_ylim(0,1.0)
    fig.text(.055,.078,"白丸は単粒子遷移。青丸と数値は直接クーロン補正後。線は3点を結ぶ目安。",fontsize=9.6,color=muted)
    fig.text(.055,.039,"右図の青灰色はAlGaN、淡灰色はGaN。WL内の正孔確率はほぼすべてQD直下に集中。",fontsize=9.6,color=muted)
    finish(fig,"01_sweep.png")
def states():
    fig,axes=plt.subplots(2,3,figsize=(13.7,7),sharex=True,sharey=True)
    fig.subplots_adjust(left=.074,right=.902,bottom=.218,top=.74,hspace=.42,wspace=.11)
    header(fig,"電子はQD上部に、正孔はQDとWLの境界付近に局在")
    vmax=max(a(r,k).max() for k in ("electron_xz","hole1_xz") for r in records)
    top=10**np.ceil(np.log10(vmax))
    norm=LogNorm(top/1.e5,top,clip=True)
    for i,(field,species) in enumerate([("electron_xz","電子 e1"),("hole1_xz","正孔 h1")]):
        for j,r in enumerate(records):
            ax=axes[i,j]
            xx,zz=a(r,"x"),a(r,"z")
            labels=a(r,"cell_ids")
            im=ax.pcolormesh(xx,zz,a(r,field),cmap="magma",norm=norm,shading="flat")
            for id_,ls in [(3,"solid"),(2,"dashed"),(1,"dotted")]:
                ax.contour(.5*(xx[1:]+xx[:-1]),.5*(zz[1:]+zz[:-1]),(labels==id_).astype(float),
                           levels=[.5],colors="#BCDBE2",linewidths=1,linestyles=ls)
            ax.set_xlim(-20.5,20.5)
            ax.set_ylim(zz.min(),zz.max())
            ax.set_yticks([12,15,18,21,24])
            ax.set_xticks([-20,-10,0,10,20])
            ax.tick_params(labelsize=9)
            if not j:
                ax.set_ylabel("z (nm)   +c →")
            if not i:
                ax.set_title(f'QD  In {r["In_percent"]}%   /   {species}',fontsize=11,pad=7)
            else:
                ax.set_xlabel("x (nm)",fontsize=10)
                ax.set_title(f'{species}    /   QD内 {100*r["candidates"][0]["hole"]["fraction"]["QD"]:.1f}%',fontsize=11,pad=7)
    cb=fig.colorbar(im,cax=fig.add_axes([.918,.218,.012,.522]))
    cb.set_label("投影確率密度 (nm$^{-2}$)",size=10)
    cb.ax.tick_params(labelsize=9)
    fig.text(.054,.085,"y方向に積分し、x–z面に投影した密度。全6図で同じ対数色尺度を使用。輪郭は中央付近の材料断面を示す。",color=muted,fontsize=10)
    fig.text(.054,.04,"実線  QD   /   破線  WL   /   点線  AlGaN        存在確率は3次元で積分。各図の横軸と縦軸の縮尺は異なる。",color=muted,fontsize=10)
    finish(fig,"02_states.png")

def diagnostic():
    fig,axes=plt.subplots(3,3,figsize=(13.5,10.2),sharey="row")
    fig.subplots_adjust(left=.083,right=.975,bottom=.148,top=.822,hspace=.52,wspace=.145)
    header(fig,"準位選択の確認   /   QD中心軸とQD外のWL")
    for j,r in enumerate(records):
        ax=axes[0,j]
        ax.set_title(f'QD  In {r["In_percent"]}%    /    QD中心軸',fontsize=11,pad=6)
        zz=a(r,"z_axis")
        for row,key,e,col in [(0,"Ec_axis","eigen_e_eV",blue),(1,"Ev_axis","eigen_v_eV",teal)]:
            ax=axes[row,j]
            ax.plot(zz,a(r,key),lw=1.5,color=col,marker=".",ms=3)
            z0,z1=min(a(r,"z")),max(a(r,"z"))
            for level in np.unique(np.round(np.array(r[e])[:,1],8)):
                ax.axhline(level,color="#A2AEBA",lw=.8,ls=":")
            ax.axhline(r[e][0][1],lw=1.5,ls="--",color=orange)
            if row==1:
                ax.axhspan(r[e][0][1]-.001,r[e][0][1],color=orange)
            ax.set_xlim(z0,z1)
            ax.set_xticks([12,14,16,18,20,22,24])
            ax.set_xlabel("z (nm)",fontsize=9,labelpad=2)
            if j==0:
                ax.set_ylabel(("伝導帯端・電子準位" if row==0 else "価電子帯端・価電子準位")+" (eV)",fontsize=10)
            ax.tick_params(labelsize=9)
            grid(ax)
        ax=axes[2,j]
        test=next(t for t in r["wl_tests"] if t["primary"])
        E,P=np.array(test["E_eV"]),np.array(test["WL_weight"])*100
        zz=a(r,"cut_z")
        wl=zz[a(r,"cut_WL")]
        dz=np.diff(wl).mean()
        ax.axvspan(wl.min()-dz/2,wl.max()+dz/2,color="#FFEBC5")
        ax.plot(zz,a(r,"cut_Ec"),color=blue,lw=1.4,marker=".",ms=4)
        ax.axhline(test["lower_shoulder_eV"],color=orange,ls="--",lw=1)
        for i in range(2):
            ax.axhline(E[i],color=teal,ls=":",lw=1.3)
        ax.set_title(f'QD外  x = {test["x_nm"]:.2f} nm   /   最低準位のWL確率 {P[0]:.1f}%',fontsize=9.5,pad=6)
        if not j:
            ax.set_ylabel("局所伝導帯端・準位 (eV)",fontsize=10)
        ax.set_xlabel("z (nm)",fontsize=9,labelpad=2)
        ax.tick_params(labelsize=9)
        grid(ax)
    fig.text(.05,.073,"上・中段   実線はバンド端、点線は固有準位。橙破線は電子最低準位と価電子最高準位。光学候補は後者から1 meV以内を選択。",fontsize=9.6,color=muted)
    fig.text(.05,.039,"下段   黄帯がWL。橙破線は下側障壁の局所最大値、緑点線は1次元の下位2準位。全準位のうち障壁未満かつWL確率50%以上を探索。",fontsize=9.6,color=muted)
    finish(fig,"03_levels.png")

if __name__=="__main__":
    overview()
    states()
    diagnostic()
