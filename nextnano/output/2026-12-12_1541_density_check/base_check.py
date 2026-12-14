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
from matplotlib.patches import Rectangle,Circle
from matplotlib.colors import LinearSegmentedColormap
# Postprocess only case D. All regional probabilities come from the saved 3D state.
k="1541_Al10_zFine.25K"
I=R/"nextnano/input"/O.name
spec=json.loads((I/"variants.json").read_text())["cases"][k]
g=spec["geometry"]
radius=g["D_nm"]/2
t=g["WL_nm"]
h=g["h_nm"]
assert sha(I/(k+".nnp"))==sha(O/k/(k+".nnp"))==spec["sha256"]
reader=run_path(str(O.parent/"2026-12-06_1541_QD_In_sensitivity/analyze.py"))["reader"]
mp=O/k/"Structure/materials.fld"
qfile=O/k/"bias_00000/Quantum/active/kp6/probability_k00000_0001.fld"
centers,(indices,)=reader.field(mp)
axes,(p,)=reader.field(qfile)
keys={str(name):int(num) for num,name in (s.split(maxsplit=1) for s in mp.with_name("material_indices.txt").read_text().splitlines()[1:] if s.strip())}
ind=[]
for v,c in zip(axes,centers):
    cv=(v[:-1]+v[1:])/2
    sl=np.argmin(abs(cv[:,None]-c[None,:]),axis=1)
    assert np.all(np.diff(sl)==1)
    np.testing.assert_allclose(c[sl],cv,atol=.0003,rtol=0)
    ind.append(sl)
mat=indices[np.ix_(*ind[::-1])]
wl=(mat==keys["WL_In15"])
x,y,z=axes
mass=p.copy()
for j in (0,1,2):
    mass=.5*(np.take(mass,range(mass.shape[j]-1),axis=j)+np.take(mass,range(1,mass.shape[j]),axis=j))
area=np.diff(y)[:,None]*np.diff(x)[None,:]
mass=mass*area[None,:,:]*np.diff(z)[:,None,None]
norm=mass.sum()
assert abs(norm-1)<3e-7
mass/=norm
w=(mass*wl).sum(0)
density=w/area
check=json.loads((O/"audit.json").read_text())["controls"][k]["hole"]["cell"]
np.testing.assert_allclose(w.sum(),check["WL_In15"],rtol=1e-9)
xc=(x[1:]+x[:-1])/2
yc=(y[1:]+y[:-1])/2
r=np.hypot(xc[None,:],yc[:,None])
rfar=np.hypot(np.maximum(abs(x[1:]),abs(x[:-1]))[None,:],np.maximum(abs(y[1:]),abs(y[:-1]))[:,None])
rnear=np.hypot(np.minimum(abs(x[1:]),abs(x[:-1]))[None,:],np.minimum(abs(y[1:]),abs(y[:-1]))[:,None])
assert 0 in x and 0 in y
mask=r<=radius
rplot=np.unique(np.r_[0,r.ravel(),radius])
cumulative=np.array([w[r<=b].sum()/w.sum() for b in rplot])
frac=w[mask].sum()/w.sum()
lo=w[rfar<=radius].sum()/w.sum()
hi=w[rnear<=radius].sum()/w.sum()
assert lo<=frac<=hi
rise=g["pitch_nm"]+g["AlGaN_nm"]
q=dict(case=k,source="25 K, kp6 state 1",source_sha256={str(a.relative_to(R)):sha(a) for a in
       (mp,mp.with_name("material_indices.txt"),qfile,I/(k+".nnp"),I/"variants.json",O/"audit.json",O/"base_check.py")},
       labels=keys,norm=float(norm),WL_lower_z_nm=rise,WL_upper_z_nm=rise+t,footprint_radius_nm=radius,
       total_WL=w.sum(),WL_under_QD=w[mask].sum(),WL_outside=w[~mask].sum(),under_given_WL=frac,
       min_max_cell_rule_given_WL=[lo,hi],WL_fraction_within_5nm=w[r<=5].sum()/w.sum(),
       material_probabilities=check,schematic_only=dict(outer_height_nm=t+h,t_nm=t,above_plane_nm=h,
       diameter_nm=2*radius,base_z=0,plot_xlim_nm=[-19,19],plot_ylim_nm=[-1.5,8.3]),
       alt_QD_outline="Only a schematic, no state recalculation for this alternative.")
print({k:v for k,v in q.items() if k not in ["source_sha256","labels","material_probabilities"]})
write("base_check.json",q)
np.savez_compressed(O/"base_check.npz",x=x,y=y,z=z,p=p,mat=mat,mass=mass,wl_mask=wl,
    xy_WL_mass=w,xy_WL_density=density,r=r,rfar=rfar,rnear=rnear,footprint=mask,rplot=rplot,cumulative=cumulative)
fig=plt.figure(figsize=(12.6,8.35))
grid=fig.add_gridspec(2,2,left=.082,right=.951,top=.814,bottom=.13,wspace=.24,hspace=.51,height_ratios=[.79,1.16])
fig.text(.05,.95,"1541   |   QD直下の組成を変えると、どこまでをWLと呼ぶか",fontsize=17)
fig.text(.05,.893,"上段は外形をそろえた仮説。下段は左の構造で計算した正孔だけを表示。縦方向は見やすいように拡大。",fontsize=10.8,color="#486379")
colWL="#5aabbb";colQD="#e68c36";colAl="#445a83"
for j in range(2):
    ax=fig.add_subplot(grid[0,j])
    ax.set(xlim=(-19,19),ylim=(-1.5,8.3))
    ax.axis("off")
    ax.set_title(["A   WLと同じ組成を底部に残す（前回の設定）","B   QD組成がAlGaNに接する（未計算）"][j],fontsize=12)
    ax.add_patch(Rectangle((-19,0),38,8.3,color="#edf3f5"))
    ax.add_patch(Rectangle((-19,-1.5),38,1.5,color=colAl))
    ax.add_patch(Rectangle((-19,0),38,t,color=colWL))
    xline=np.linspace(-radius,radius,401)
    ax.fill_between(xline,0 if j else t,t+h*np.sqrt(np.maximum(1-(xline/radius)**2,0)),color=colQD)
    ax.hlines(t,-19,19,color=ink,ls=":",lw=1)
    for xx,yy,label,c in [(-14.95,t/2,"WL",ink),(-14.95,5,"GaN",ink),(0,4.05,"QD",ink),
        (0,t/2,("WL組成" if not j else "QD組成"),ink),(0,-.79,"AlGaN","white")]:
        ax.text(xx,yy,label,ha="center",va="center",color=c,fontsize=10)
    for v,v2,xx,tx in [(0,t+h,16.3,"全高"),(t,t+h,11.9,"突出量")]:
        ax.annotate("",xy=(xx,v),xytext=(xx,v2),arrowprops=dict(arrowstyle="<->",color=ink,lw=1))
        ax.text(xx+.4,(v+v2)/2,tx,ha="left",va="center",fontsize=8.4)
    ax.hlines(t+h,0,17,color=grey,lw=.8,ls="--")
ax=fig.add_subplot(grid[1,0])
cm=LinearSegmentedColormap.from_list("mass",["#f0f6f8","#65bdba","#127484","#15345a"])
im=ax.pcolormesh(x,y,density,cmap=cm,shading="flat",vmin=0)
ax.add_patch(Circle((0,0),radius,fill=False,edgecolor="#ba511a",ls="--",lw=1.8))
ax.set_aspect("equal")
ax.set(xlabel="x (nm)",ylabel="y (nm)",title="A   WL内の正孔分布（上から見た図）")
cb=fig.colorbar(im,ax=ax,pad=.052,shrink=.89)
cb.set_label("WLの厚さ方向に積分した確率密度 (nm⁻²)",fontsize=8.5)
ax=fig.add_subplot(grid[1,1])
ax.step(rplot,cumulative*100,where="post",lw=2.4,c=blue)
ax.axvline(radius,color="#ba511a",ls="--",lw=1.8)
ax.plot(radius,100*frac,"o",color="#ba511a",ms=6)
ax.text(radius+1,74,f"QD底面の半径 {radius:.2f} nm\n内側に {frac*100:.2f}%",fontsize=10.4,color="#9d470e")
ax.set(xlabel="中心からの距離 (nm)",ylabel="WL内の確率を100%とした累積割合 (%)",
    xlim=(0,rplot.max()),ylim=(0,107),title="A   QDの直下にどれだけ集中しているか")
ax.grid(axis="y",alpha=.22)
fig.text(.052,.042,"点線の円と縦線はQD底面の境界。25 K、代表QD直径21.686 nm、前回の条件Dの最高価電子状態。移動速度や実測の組成を示す図ではない。",fontsize=9)
fig.savefig(V/"04_base_check.png",dpi=150)
