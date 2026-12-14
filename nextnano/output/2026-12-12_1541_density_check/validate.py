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

from runpy import run_path
from openpyxl import load_workbook
import re
I=R/"nextnano/input"/O.name
PRE=O.parent/"2026-12-11_1541_TEM_transfer"
CAL=O.parent/"2026-12-06_1541_WL_less_than_QD"
old="1541_wl15_qd18p85_25K"
cur="1541_Al10_anchor.25K"
names=[cur,"1541_Al10_xy57.5.25K","1541_Al10_zEDS.25K","1541_Al10_zFine.25K"]
ref=run_path(str(O.parent/"2026-12-06_1541_QD_In_sensitivity/analyze.py"))
reader=ref["reader"]
def read(p):return json.loads(p.read_text())
orig=read(CAL/"comparison.json")
peak=orig["target"]["peak_eV"]
f=R/orig["source"]["file"]
assert sha(f)==orig["source"]["sha256"]
wb=load_workbook(f,read_only=True,data_only=True)
line=[c.value for c in wb[orig["source"]["sheet"]][17][:5]]
wb.close()
assert peak in line and 25 in line and 514.8 in line
prior=next(v for v in orig["trials"] if v["case"]==old)
TEM=read(R/"TEM_QD/output/2026-12-12_1541_pitch_check/pitch.json")
spec=read(I/"variants.json")
assert spec["TEM_sha256"]==TEM["sha256"]
rows=spec["TEM_rows"]
caps=[spec["cases"][n]["geometry"]["GaN_nm"] for n in names[1:]]
summary=dict(density=spec["density"],source=orig["source"],target=orig["target"],prior_calibration_eV=prior["corrected_eV"],
      files={},controls={},table="Each test changes one geometry or one discretization, no new fit.")
for p in [I/"variants.json",I/"params_snapshot.csv",PRE/"levels.json",O/"levels.json",CAL/"comparison.json",
          R/"TEM_QD/output/2026-12-12_1541_pitch_check/pitch.json",O/"extract.py",O/"validate.py"]:
    summary["files"][str(p.relative_to(R))]=sha(p)
summary["not_fitting"]={str(u):[p["line"] for p in rows if p["h_nm"]>=u] for u in (caps[0],caps[1],caps[1]+1.9)}
# Fit-free control. Integrate over material cells, without assigning a full node weight to one side of an interface.
def measure(folder,g,carrier,xyz,mat,prefix):
    ax,vol,mask,prob,legacy=reader.get_state(folder/carrier,1,g)
    index=[]
    for axis,centers in zip(ax,xyz):
        target=(axis[:-1]+axis[1:])/2
        k=np.argmin(abs(target[:,None]-centers[None,:]),axis=1)
        assert np.all(np.diff(k)==1)
        np.testing.assert_allclose(centers[k],target,atol=3e-4,rtol=0)
        index.append(k)
    cells=mat[np.ix_(*index[::-1])]
    avg=prob.copy()
    for i in range(3):
        avg=(np.take(avg,np.arange(avg.shape[i]-1),axis=i)+np.take(avg,np.arange(1,avg.shape[i]),axis=i))/2
    x,y,z=ax
    masses=avg*np.diff(z)[:,None,None]*np.diff(y)[None,:,None]*np.diff(x)[None,None,:]
    np.testing.assert_allclose(masses.sum(),legacy["norm"],atol=1e-7)
    frac={k:float(masses[cells==k].sum()/masses.sum()) for k in np.unique(mat)}
    assert abs(sum(frac.values())-1)<1e-6
    zmass=(prob*vol).sum((1,2))/legacy["norm"]
    label="QD_In18p85" if carrier=="Gamma" else "WL_In15"
    return dict(node=legacy,cell=frac,zmean_nm=float(z@zmass),target_cell=frac[label],
                actual_bounds_nm=[[float(t.min()),float(t.max())] for t in ax],
                sampled_shape_xyz=list(map(len,ax)))
levels={**read(PRE/"levels.json"),**read(O/"levels.json")}
data={}
for n in names:
    root=PRE if n==cur else O
    path=root/n
    inp=I.parent/root.name
    cfg=read(inp/"variants.json")["cases"][n]
    g=cfg["geometry"]
    rec=levels[n]
    assert rec["input_sha256"]==cfg["sha256"]==sha(path/(n+".nnp"))==sha(inp/(n+".nnp"))
    assert all((path/s).exists() for s in ("copy_complete.txt","job_done.txt"))
    log=(root/(n+".log")).read_text(encoding="utf-8-sig")
    assert "nextnano++ 2.4.27" in log and log.startswith("Exit code: 0") and "DONE." in log
    assert log.count("-direction:  periodic")==3
    for k,v in cfg["materials"].items():ref["verified_qd_values"](path,k,v,25)
    assert cfg["materials"]==spec["cases"][names[1]]["materials"]
    xyz,m,ec,ev=reader.device(path)
    x,y,z=xyz
    xx,yy=[np.argmin(abs(q)) for q in (x,y)]
    center=m[:,yy,xx]
    base=g["pitch_nm"]+g["AlGaN_nm"]+g["WL_nm"]
    top=base+g["h_nm"]
    roof=2*g["pitch_nm"]
    zm=reader.table(path/"grid_z.dat")[:,0]
    region=(z>top-1)&(z<roof+.75)
    edge=zm[(zm>=top-1)&(zm<=roof+.75)]
    assert len(edge)>=2
    classes=["GaN","Barrier_Al10","WL_In15","QD_In18p85"]
    for k,u in {"zcenter_nm":z,"central_material":np.array([classes.index(a) for a in center]),"zedge_nm":zm,
                "Ec":ec[:,yy,xx],"Ev":ev[:,yy,xx],"x":x,"y":y}.items():data[n+"/"+k]=u
    L=np.ptp(reader.table(path/"grid_x.dat")[:,0])
    assert abs(L-g["lateral_period_nm"])<1e-6 and 1e14/L**2>3e10
    q=path/"bias_00000/Quantum/active"
    e,h=[measure(q,g,k,xyz,m,n) for k in ["Gamma","kp6"]]
    elec,hole=[float(t.split(":")[1].split()[0]) for t in (path/"bias_00000/total_charges.txt").read_text().splitlines()[:2]]
    summary["controls"][n]=dict(L_nm=L,density_per_layer_cm2=1e14/L**2,period_nm=g["pitch_nm"],
         axial_GaN_nm=roof-top,axial_GaN_centers=int(np.sum((center=="GaN")&(z<roof)&(z>top))),
         center_xy_nm=[x[xx],y[yy]],grid_apex_nm=edge.tolist(),zaxis_sample=list(zip(z[region].tolist(),center[region].tolist())),
         optical_eV=rec["photon_eV"],wavelength_nm=rec["wavelength_nm"],residual_meV=(rec["photon_eV"]-peak)*1000,
         change_vs_46_meV=(rec["photon_eV"]-levels[cur]["photon_eV"])*1000,WL_offset_meV=1000*rec["WL_minus_QD_eV"],
         radiative_ratio=rec["radiative_proxy"]/levels[cur]["radiative_proxy"],electron=e,hole=h,
         zsep_nm=e["zmean_nm"]-h["zmean_nm"],classical_e=elec,classical_h=hole,
         direct_meV=rec["transitions"][0]["direct_eV"]*1e3,sha256=rec["input_sha256"])
    print(n,"E, residual, count, cell, nodes",rec["photon_eV"],summary["controls"][n]["residual_meV"],summary["controls"][n]["axial_GaN_centers"],
          e["target_cell"],h["target_cell"],e["node"]["weight_QD"],h["node"]["weight_WL"])
cs=list(summary["controls"].values())
for n in names[1:]:
    for key in ("x","y"):
        u=data[n+"/"+key];v=data[cur+"/"+key]
        np.testing.assert_allclose(u[np.abs(u)<23],v,atol=.0003,rtol=0)
np.testing.assert_allclose(data[names[1]+"/zcenter_nm"],data[cur+"/zcenter_nm"],atol=.0003,rtol=0)
summary["classes"]=classes
for j in range(1,5):
    n=f"1541_Al10_bin{j}.25K"
    cfg=read(I.parent/PRE.name/"variants.json")["cases"][n]
    assert sha(PRE/n/(n+".nnp"))==cfg["sha256"]==levels[n]["input_sha256"]
    xyz,mt,_,_=reader.device(PRE/n)
    q=PRE/n/"bias_00000/Quantum/active"
    e,h=[measure(q,cfg["geometry"],k,xyz,mt,n) for k in ["Gamma","kp6"]]
    summary.setdefault("bin_check",{})[n]=dict(electron=e,hole=h,sha256=cfg["sha256"])
    print(n,e["target_cell"],h["target_cell"])
bset=list(summary["bin_check"].values())+cs
fig2,axs=plt.subplots(1,2,figsize=(12.5,4.9))
fig2.subplots_adjust(left=.104,right=.958,bottom=.23,top=.745,wspace=.29)
fig2.text(.055,.93,"1541    |    界面の扱いによる局在確率の変化",fontsize=16)
fig2.text(.055,.846,"基底状態の同じ波動関数を2種類の方法で積分。群1～4は前回の代表形状、A～Dは今回の条件比較。",fontsize=10)
for ax,k,legacy,title in zip(axs,("electron","hole"),("weight_QD","weight_WL"),("電子のQD内確率","正孔のWL内確率")):
    for i,u in enumerate(bset):
        vals=np.array([u[k]["node"][legacy],u[k]["target_cell"]])*100
        ax.plot([i,i],vals,color="#a7b9c7",lw=2.4)
        ax.scatter(i,vals[0],c=red,s=28,label="節点で分類" if i==0 else None,zorder=4)
        ax.scatter(i,vals[1],c=blue,s=31,label="材料セルで積分" if i==0 else None,zorder=4)
    ax.axvline(3.5,color=grey,ls="--",lw=.9)
    ax.set(xticks=range(8),xticklabels=["群1","群2","群3","群4","A","B","C","D"],ylabel="確率 (%)",title=title)
    ax.set_ylim(min(75,100*min(min(u[k]["node"][legacy],u[k]["target_cell"]) for u in bset)-4),100)
    ax.grid(axis="y",alpha=.2)
axs[0].legend(loc="lower center",ncol=2,bbox_to_anchor=(.5,-.37))
fig2.text(.56,.069,"差は積分法の感度。測定誤差や信頼区間ではない。",fontsize=9)
fig2.savefig(V/"03_integration.png",dpi=140)
summary["z_refine_delta_meV"]=1000*(cs[3]["optical_eV"]-cs[2]["optical_eV"])
write("audit.json",summary)
np.savez_compressed(O/"axis.npz",**data)

fig,ax=plt.subplots(2,2,figsize=(12.7,8.35))
fig.subplots_adjust(left=.112,right=.966,top=.835,bottom=.132,wspace=.31,hspace=.55)
fig.text(.055,.952,"試料1541   |   縦周期と面内密度を分けた検証",fontsize=18)
fig.text(.055,.902,"25 K、代表QD 21.686 × 4.805 nm、In 組成 QD 18.85%・WL 15%。A は既存の計算、B～D は今回の nextnano++ 計算。",fontsize=10)
colors=[grey,blue,red,teal]
ys=np.arange(3,-1,-1)
labs=["A   既存","B   面内変更","C   縦変更","D   Cを細分"]
def ylabel(a):
    a.set_yticks(ys,labs)
    a.set_ylim(-.63,3.63)
    a.grid(axis="x",alpha=.2)
    a.set_axisbelow(True)
a=ax[0,0]
ylabel(a)
a.set(title="1   1層の等価面密度",xlabel="QD面密度  (10¹⁰ cm⁻²)",xlim=(2.65,5.58))
a.axvspan(2.65,3,color="#f8ebe6")
a.axvline(3,ls="--",c=red,lw=1)
for y,row,c in zip(ys,cs,colors):
    d=row["density_per_layer_cm2"]/1e10
    a.scatter(d,y,c=c,s=60)
    a.text(d+.09,y,f"{d:.3f}   ({row['L_nm']:g} nm)",va="center",fontsize=9)
a=ax[0,1]
ylabel(a)
a.axvline(0,color=ink,ls="--",lw=1.3)
a.set(title="2   25 K CWPL  2.408 eV からのずれ",xlabel="発光候補 − 実測  (meV)",xlim=(-95,52))
for y,row,c in zip(ys,cs,colors):
    r=row["residual_meV"]
    a.barh(y,r,height=.39,color=c)
    a.text(r+(-3 if r<0 else 3),y,f"{r:+.1f}",ha="right" if r<0 else "left",va="center")
a=ax[1,0]
ylabel(a)
a.set(title="3   QD頂上に近い列の材料セル",xlabel="QD頂上を基準にした z  (nm)",xlim=(-1.0,3.4),ylim=(-.6,4.05))
for n,row,y in zip(names,cs,ys):
    zc=data[n+"/zcenter_nm"]
    gm=data[n+"/zedge_nm"]
    top=2*row["period_nm"]-row["axial_GaN_nm"]
    for k,ix in enumerate(data[n+"/central_material"]):
        if gm[k+1]-top< -1 or gm[k]-top>3.4:continue
        a.barh(y,gm[k+1]-gm[k],left=gm[k]-top,height=.47,color=[teal,blue,grey,red][ix],edgecolor="white",lw=.62)
    a.vlines([0,row["axial_GaN_nm"]],y-.37,y+.37,color=ink,ls=":",lw=1.1)
a.text(.965,.97,"赤 QD　緑 GaN　青 AlGaN",transform=a.transAxes,ha="right",va="top",fontsize=8.5)
a=ax[1,1]
ylabel(a)
a.set(title="4   基底の電子・正孔の局在確率",xlabel="材料セル別の確率積分 (%)",xlim=(0,113))
for y,row in zip(ys,cs):
    for j,(t,k) in enumerate([("electron","電子のQD内"),("hole","正孔のWL内")]):
        r=row[t]["target_cell"]*100
        a.barh(y+.17-j*.34,r,height=.29,color=(blue,red)[j],label=k if y==3 else None)
        a.text(r+1,y+.17-j*.34,f"{r:.1f}",va="center",fontsize=8.3)
a.legend(loc="upper left",ncol=2,bbox_to_anchor=(0,1.04),fontsize=8.3)
a.set_ylim(-.63,4.05)
fig.text(.055,.031,"B は下限を超える試算。C・D は Al 像由来の積層周期。3 の点線は設計境界、色は出力格子の材料。4 はセル8頂点で積分。",fontsize=9.2)
fig.savefig(V/"02_controls.png",dpi=150)
