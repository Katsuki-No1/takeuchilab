"""1541 model audit. Reuse the published temperature holdout. No optimization."""
from pathlib import Path
import sys, json, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.lines import Line2D

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
sys.path.insert(0, str(ROOT/"scripts"))
from fit_1541_two_state import load_trace, sha, TR
SRC = ROOT/"data_PL/2026/2026.05.26_1541_carrier_density"
PREV = OUT.parent/"2026-12-12_1541_transfer_validation"
LEVELS = ROOT/"nextnano/output/2026-12-11_1541_TEM_transfer/levels.json"
VIS = OUT/"visualize"
VIS.mkdir(exist_ok=True)
rel = lambda p: str(p.relative_to(ROOT))
prev = json.loads((PREV/"summary.json").read_text())
old = np.load(PREV/"plot_data.npz")
levels = json.loads(LEVELS.read_text())
sources = [PREV/"summary.json",PREV/"plot_data.npz",LEVELS,PREV/"compare.py",
           ROOT/"scripts/fit_1541_two_state.py",Path(__file__).resolve()]
files = {int(re.search(r"_(\d+)uW_", p.name)[1]):p for p in SRC.rglob("*.img")}
power = np.array(sorted(files))
assert power.tolist()==[50,100,250,500,1000]
windows = np.array([[10.,40.],[80.,120.],[160.,220.],[-150.,-50.],[350.,400.]])
refname = ["scalar","pre","tail"]
z = dict(power_uW=power, windows_ns=windows)
report = dict(hashes={rel(p):sha(p) for p in sources}, files={}, window_order=["early","middle","late","pre","tail"],
              contrast_reference=refname,temperature_K=15,units="ns, nm, meV, counts",
              energy="hc = 1239.841984 eV nm; native pixel counts, no Jacobian",fits=0)
# 15 K blind prediction already stored in the earlier temperature-fold analysis.
idx = np.flatnonzero(old["temp_trpl"]==15).item()
tt = old["TRPL/15/tfit"]
prediction = old["main/No transfer/hold_tr"][idx]
z.update(held_time=tt,held_no_transfer=prediction)
hc=1239.841984
def masks(t):
    return np.array([(t>=l)&(t<=u) for l,u in windows])

def summarize(areas):
    # First 2 columns are M0, M1. Last 2 are blue and red counts.
    diff = areas[None,:3,:]-np.stack([np.zeros(4),areas[3],areas[4]])[:,None,:]
    centroid = diff[:,:,1]/diff[:,:,0]
    shift = centroid[:,1:]-centroid[:,[0]]
    ratio = diff[:,1:,2:]/diff[:,[0],2:]
    return diff,centroid,shift,ratio

def sensitivity(x,mask):
    # Omit one contiguous fifth in a single window at a time; deterministic sensitivity, not CI.
    out=[]
    for m in mask:
        for block in np.array_split(np.flatnonzero(m),5):
            keep=mask.copy()
            keep[:,block]=False
            out.append(np.array([x[r].mean(axis=0) for r in keep]))
    return np.array(out)

def calc_hold():
    u=np.array([prediction[:,r].mean(axis=1) for r in masks(tt)[[0,1,2,4]]])
    return (u[1:3]-u[-1])/(u[0]-u[-1])
z["held_ratios"] = calc_hold()
for power_i,path in sorted(files.items()):
    a=load_trace(path)
    t,w,raw,v,ref,sub = [a[k] for k in ("time","wave","raw","v","ref","corrected")]
    dt=t-a["peak"]
    use=masks(dt)
    b=np.array([(w>=505)&(w<525),(w>=545)&(w<575)])
    whole=(w>=505)&(w<=575)
    bands=np.stack([sub[:,j].sum(axis=1) for j in b])
    m=np.column_stack([sub[:,whole].sum(1),sub[:,whole]@(hc*1000/w[whole]),bands.T])
    areas=np.stack([m[r].mean(0) for r in use])
    diffs,cent,shift,ratio=summarize(areas)
    alt=sensitivity(m,use)
    variants=[summarize(x) for x in alt]
    shifts=np.array([s[2] for s in variants])
    ratios=np.array([s[3] for s in variants])
    sp=np.stack([sub[r].mean(0) for r in use])
    fit=a["fit_rows"]
    delta=bands[:,fit]-bands[:,use[4]].mean(1,keepdims=True)
    norm=np.sqrt(np.mean(delta**2))
    contrast=delta/norm
    if power_i==1000:
        assert sha(path)==prev["trpl_source"]["15"]["sha256"]
        for name,item in [("raw",raw),("tfit",dt[fit]),("masks",b),("contrast",contrast)]:
            np.testing.assert_allclose(item,old["TRPL/15/"+name],atol=1e-10)
    assert use.sum(axis=1).min()>=10 and ref.sum()==20 and raw.shape==(480,640)
    copies=[rel(p) for p in TR.parent.rglob(path.name) if sha(p)==sha(path)]
    data=dict(t=t,dt=dt,w=w,v=v,ref=ref,fit=fit,raw=raw,corrected=sub,scalar=a["bg"],
              peak_index=a["peak_index"],masks=use,bands_mask=b,whole=whole,bands=bands,
              moments=m,window_means=areas,spectra=sp,diff=diffs,centroid=cent,shift=shift,
              ratio=ratio,omit_areas=alt,omit_shift=shifts,omit_ratio=ratios,contrast=contrast,rms=norm)
    z.update({str(power_i)+"/"+key:value for key,value in data.items()})
    report["files"][power_i]=dict(path=rel(path),sha256=sha(path),copies=copies,header=a["metadata"],
          peak_ns=float(a["peak"]), Vref_mean=float(v[ref].mean()),scalar=float(a["bg"]), n_pixels=len(w),
          n_by_band=b.sum(1).tolist(),n_whole=int(whole.sum()),ref_rows=int(ref.sum()),n_by_window=use.sum(1).tolist(),
          limits_ns=[[float(dt[k].min()),float(dt[k].max())] for k in use],
          shift_meV=shift.tolist(),ratios=ratio.tolist(),norm=float(norm))
    print(power_i,"mid/early,late/early",ratio[2].round(3).tolist(),"mid shift",shift[:,0].round(2),
          "tail sensitivity",shifts[:,2,0].min().round(2),shifts[:,2,0].max().round(2),len(copies))

# Audit of terms from the archived full temperature fit. No new III-N structure calculation.
r=[levels[f"1541_Al10_bin{i}.25K"] for i in range(1,5)]
arr=lambda key:np.array([row[key] for row in r])
counts=np.array(prev["counts_by_group_bin"]).sum(0)
f=counts/counts.sum()
p=np.array(prev["results"]["No transfer"]["fit"]["params"])
opt=arr("radiative_proxy")
g=np.exp(p[0])*opt/np.median(opt)
hwl=np.array([row["transitions"][0]["h"]["weight_WL"] for row in r])
eqd=np.array([row["electron"]["weight_QD"] for row in r])
hqd=np.array([row["transitions"][0]["h"]["weight_QD"] for row in r])
parts=old["band_weights"]*(f*g)[None,:]
fraction=parts/parts.sum(1,keepdims=True)
temp=np.union1d(old["temp_trpl"],old["temp_cw"])
kt=8.617333262145e-5*temp[:,None]
esc=prev["config"]["fixed"]["WL_attempt_ns_inv"]*np.exp(-arr("WL_minus_QD_eV")/kt)
nr=np.exp(p[1])+np.exp(p[2]-p[3]/kt)
prob=esc/(esc+nr+g)
z.update(counts=counts,radiative_rate=g,band_fraction=fraction,band_weights=old["band_weights"],temperature=temp,
         first_escape=prob,nr=nr,wl_rate=esc,params=p,hwl=hwl,hqd=hqd,eqd=eqd,gap=arr("WL_minus_QD_eV"),photon=arr("photon_eV"))
print("held",z["held_ratios"],"rad ns",1/g,"L/S",np.exp(p[4]),"fractions",fraction)
print("150,300 K smallest",esc[np.isin(temp,[150,300]),0],prob[np.isin(temp,[150,300]),0])
print("15K mid/early sensitivities",z["1000/omit_ratio"][:,2,0,:].min(0),z["1000/omit_ratio"][:,2,0,:].max(0))
np.savez_compressed(OUT/"audit.npz",**z)
(OUT/"conditions.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")

# Graphics use the arrays above, without smoothing, fitting, or clipping the data.
font=Path("/mnt/c/Windows/Fonts/meiryo.ttc")
if font.is_file():
    fm.fontManager.addfont(str(font))
    plt.rcParams["font.family"]=fm.FontProperties(fname=font).get_name()
plt.rcParams.update({"font.size":10,"axes.titlesize":12,"axes.titlepad":10,"axes.titlelocation":"left",
    "axes.spines.right":False,"axes.spines.top":False,"axes.edgecolor":"#8494a3","axes.labelcolor":"#304355",
    "text.color":"#152e45","axes.titlecolor":"#123856","axes.unicode_minus":False,
    "legend.frameon":False,"legend.fontsize":9,"xtick.color":"#42566a","ytick.color":"#42566a"})
blue,red,green,violet,grey="#006CB5","#C54C27","#007A66","#8445A6","#5E6F80"
wc=[blue,red,green,violet,grey]
def style(ax,title,x,y):
    ax.set(title=title,xlabel=x,ylabel=y)
    ax.grid(axis="y",alpha=.18)
    ax.set_axisbelow(True)
def save(fig,file,head,sub,foot):
    fig.suptitle(head,x=.055,y=.98,ha="left",fontsize=17,color="#113959",weight="bold")
    fig.text(.055,.927,sub,fontsize=10,color="#395774")
    fig.text(.055,.018,foot,color="#395774",fontsize=9)
    fig.savefig(VIS/(file+".png"),facecolor="white",dpi=145)
    plt.close(fig)
def dat(P,k):return z[f"{P}/{k}"]
def interval(ax,x,y,other,c,lab,marker="o"):
    lo=np.minimum(y,other.min(axis=1))
    hi=np.maximum(y,other.max(axis=1))
    ax.errorbar(x,y,yerr=(y-lo,hi-y),color=c,capsize=3,marker=marker,lw=1.6,label=lab,ms=6)
P=1000
fig,axes=plt.subplots(2,2,figsize=(12,8.1))
fig.subplots_adjust(left=.09,right=.97,bottom=.125,top=.845,hspace=.58,wspace=.25)
for j,ax in enumerate(axes[0]):
    dt=dat(P,"dt")
    msk=dat(P,"fit")
    ax.axvspan(350,400,color="#edf1f6")
    for i in (0,1,2):
        ax.axvspan(*windows[i],color=wc[i],alpha=.065)
    ax.scatter(dt[msk],dat(P,"contrast")[j],s=10,alpha=.64,color=[blue,red][j],label="実測")
    ax.plot(tt,prediction[j],lw=2.2,color="#102C40",label="移動なし・15 K 保留予測")
    ax.axhline(0,color=grey,lw=.6)
    style(ax,["A   短波長側   505–525 nm","B   長波長側   545–575 nm"][j],"全波長和の最大からの時間 (ns)","二帯域共通の規格化信号")
    ax.legend(loc="upper right",fontsize=8.6)
ax=axes[1,0]
x=np.arange(len(power))
for j,c in enumerate((blue,red)):
    obs=np.array([dat(q,"ratio")[2,0,j] for q in power])
    spread=np.array([dat(q,"omit_ratio")[:,2,0,j] for q in power])
    interval(ax,x+(j-.5)*.08,obs,spread,c,["短波長","長波長"][j])
    ax.axhline(z["held_ratios"][0,j],color=c,ls="--",lw=1.4)
ax.set_xticks(x,power)
style(ax,"C   中期に残る信号の割合","励起パワー (µW)","中期 / 初期   (後半窓との差)")
ax.legend(loc="lower right",ncol=2)
ax.text(.015,.92,"破線は固定モデルの予測",transform=ax.transAxes,fontsize=8.5,bbox=dict(facecolor="white",edgecolor="none",alpha=.8))
ax=axes[1,1]
ax.axhline(0,color=grey,lw=.8)
for j,c in enumerate((grey,violet,green)):
    obs=np.array([dat(q,"shift")[j,0] for q in power])
    spread=np.array([dat(q,"omit_shift")[:,j,0] for q in power])
    interval(ax,x+(j-1)*.09,obs,spread,c,["スカラーのみ","前方窓との差","後半窓との差"][j],["s","o","D"][j])
ax.set_xticks(x,power)
style(ax,"D   重心の変化は参照窓に依存","励起パワー (µW)","中期 − 初期 (meV)")
ax.legend(loc="upper right",ncol=3,fontsize=8.5,handlelength=1.25,columnspacing=.8)
ax.margins(y=.19)
save(fig,"01_dynamics","1541   |   15 Kで観測した減衰とスペクトルの変化",
     "上段は 1000 µW。下段は初期 10–40 ns と中期 80–120 ns を比較。縦線は各窓を5分割し1区間ずつ除いた変動幅で、信頼区間ではない。",
     "前方窓 −150～−50 ns、後半窓 350–400 ns。D は 505–575 nm 内のカウント重心。差分の重心は単一遷移のピークを表さない。")

fig,axes=plt.subplots(2,2,figsize=(12,8.05))
fig.subplots_adjust(left=.094,right=.97,bottom=.13,top=.84,hspace=.59,wspace=.28)
x=np.arange(1,5)
ax=axes[0,0]
for a,c,label,offset in [(eqd,blue,"電子のQD内確率",-.18),(hwl,red,"正孔のWL内確率",.18)]:
    ax.bar(x+offset,100*a,.34,color=c,label=label)
ax.set_xticks(x)
ax.set_ylim(0,120)
ax.legend(loc="upper center",ncol=2)
style(ax,"A   採用した発光状態の位置","TEM体積区分  (小 → 大)","確率 (%)")
ax=axes[0,1]
ax.bar(x,opt/opt[-1],color=[blue,"#48839C","#94817B",red],width=.6)
ax.set_yscale("log")
ax.set_ylim(.6,420)
ax.set_xticks(x,[f"群{i}   {q:.0f} nm" for i,q in zip(x,arr("wavelength_nm"))],fontsize=8.5)
for i,y in enumerate(opt/opt[-1]):
    ax.text(x[i],1.2*y,f"{y:.1f}",ha="center",fontsize=9)
style(ax,"B   固定された放射率の比","計算上の発光波長","群4を1とした比")
ax=axes[1,0]
left=np.zeros(2)
for j,c in enumerate((blue,"#48839C","#94755F",red)):
    v=100*fraction[:,j]
    ax.barh([1,0],v,left=left,height=.53,color=c,label="群"+str(j+1))
    for k,n in enumerate(v):
        if n>8:ax.text(left[k]+.5*n,1-k,f"{n:.1f}%",ha="center",va="center",color="white",fontsize=9)
    left+=v
ax.set_yticks([0,1],["長波長","短波長"])
ax.set_ylim(-.48,1.8)
ax.set_xlim(0,100)
ax.legend(ncol=4,loc="upper center",columnspacing=1.1)
style(ax,"C   計算の初期発光に占める各群の割合","帯域内の計算寄与率 (%)","")
ax=axes[1,1]
for j,c in enumerate((blue,"#48839C","#94755F",red)):
    ax.plot(temp,prob[:,j]*100,".-",color=c,label=f"群{j+1}   {z['gap'][j]*1000:.0f} meV")
style(ax,"D   最初の過程がWL脱出となる確率","温度 (K)","脱出 / 全過程 (%)")
ax.legend(loc="upper left",ncol=2,columnspacing=1)
save(fig,"02_assumptions","1541   |   前回の計算で固定した条件とその影響",
     "25 Kの既存nextnano++準位と移動なしモデルの全温度推定値を使用。C は観測窓の開始時、D は電子の局所WL準位差を障壁とした場合。",
     "A は各群の基底電子と最上位正孔。C は後半平均との差を取る前の寄与。D は最初の脱出の分岐であり、他のQDへの到達率ではない。")

fig,axes=plt.subplots(5,3,figsize=(15,15))
fig.subplots_adjust(left=.068,right=.98,bottom=.08,top=.878,hspace=.52,wspace=.28)
for i,q in enumerate(power):
    d=lambda k:dat(q,k)
    t,dt,w,v,ref,fit=[d(k) for k in ("t","dt","w","v","ref","fit")]
    ax=axes[i,0]
    ax.plot(t,v,color=grey,lw=1)
    ax.scatter(t[ref],v[ref],color="#c08700",s=10,zorder=3)
    ax.axvline(t[np.argmax(v)],color="k",ls=":",lw=.9)
    ax.axhline(v[ref].mean(),color="#c08700",ls="--",lw=.9)
    for m,c in zip(d("masks"),wc):
        ax.scatter(t[m],v[m],s=6,c=c)
    ax.set_ylabel(f"{q} µW\nV (counts)")
    ax.text(.045,.065,f"Vref {v[ref].mean():.1f} / 640 = {d('scalar'):.3f}\n最大 {t[v.argmax()]:.1f} ns",fontsize=8.5,
            transform=ax.transAxes,bbox=dict(facecolor="white",edgecolor="none",alpha=.85))
    ax=axes[i,1]
    for low,high,c in [(505,525,blue),(545,575,red)]:
        ax.axvspan(low,high,color=c,alpha=.08)
        for u in (low,high):ax.axvline(u,lw=.6,color=c,ls=":")
    for k in (3,4,2,1,0):ax.plot(w,d("spectra")[k],color=wc[k],lw=.78)
    ax.axhline(0,color="#222",lw=.6)
    ax.set_ylabel("平均 counts / 画素")
    ax=axes[i,2]
    for j,c in enumerate((blue,red)):
        ax.plot(dt,d("bands")[j],color=c,lw=.6,alpha=.45)
        ax.scatter(dt[fit],d("bands")[j,fit],color=c,s=4)
        ax.axhline(d("bands")[j,d("masks")[4]].mean(),color=c,lw=.9,ls="--")
    for v0 in (10,350,400):ax.axvline(v0,color=grey,ls=":",lw=1.)
    ax.set_ylabel("帯域和 (counts)")
for i,(title,label) in enumerate(zip(("A   生の全640画素の和と参照点","B   スカラー補正後のスペクトル","C   短・長波長の和と解析窓"),("保存時間 (ns)","波長 (nm)","最大からの時間 (ns)"))):
    axes[0,i].set_title(title)
    axes[-1,i].set_xlabel(label)
fig.legend([Line2D([0],[0],color=c) for c in wc+["#c08700"]],
           ["初期 10–40","中期 80–120","後期 160–220","前方 −150～−50","後半 350–400","背景 950–990 (保存時間)"],
           ncol=6,loc="upper center",bbox_to_anchor=(.5,.922),fontsize=9)
save(fig,"03_processing","1541   |   15 K  各パワーの入力と窓選択",
     "上から 50、100、250、500、1000 µW。A の破線は背景用平均。B の帯と C の青は 505–525 nm、赤は 545–575 nm。C は点が 10–400 ns、破線が後半平均。",
     "窓の単位は ns。B は時間方向のみ窓内平均。波長方向の平滑化、負値の切り捨て、端の削除、波長別背景補正なし。")
