"""Plots of both conditional forward problems. Uses only the saved exact data."""
from pathlib import Path
import numpy as np, json
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
for f in ["meiryo.ttc","meiryob.ttc"]:
    fm.fontManager.addfont("/mnt/c/Windows/Fonts/"+f)
navy="#162E4C";blue="#1469A9";green="#008579";orange="#C15420";grey="#546B82";red="#AA3B5D"
mpl.rcParams.update({"font.family":"Meiryo","font.size":11,"axes.unicode_minus":False,"axes.edgecolor":"#C8D5DE","axes.spines.top":False,"axes.spines.right":False,"axes.labelcolor":grey,"text.color":navy,"xtick.color":grey,"ytick.color":grey,"axes.axisbelow":True,"axes.titleweight":"bold","axes.titlesize":13,"legend.frameon":False,"legend.fontsize":10})
p=Path(__file__).resolve().parent
folder=p/"visualize"
folder.mkdir(exist_ok=True)
def read(f):return json.loads((p/f).read_text())
def fig(title,subtitle,rows,cols,h=7.4,w=13.6):
    f,axs=plt.subplots(rows,cols,figsize=(w,h),squeeze=False)
    f.subplots_adjust(top=1-1.52/h,bottom=.96/h,left=.076,right=.97,hspace=.51,wspace=.27)
    f.text(.05,1-.43/h,title,fontsize=18,weight="bold")
    f.text(.05,1-.82/h,subtitle,fontsize=11,color=grey)
    for ax in axs.flat:ax.grid(True,axis="y",lw=.75,color="#E2EAF0")
    return f,axs
def finish(f,key,note):
    f.text(.05,.18/f.get_figheight(),note,fontsize=10,color=grey)
    f.savefig(folder/(key+".png"),dpi=143,facecolor="white")
    plt.close(f)
def title(a,s):a.set_title(s,loc="left",pad=11)
labels=["TRPL概数","1 mW","5 mW","10 mW","分極源ゼロ"]
tags=["dark","low","cw","high","flat"]
obs=[530,520,514.8,507]
colors=[navy,grey,green,orange,red]
a=read("states.json")
def comparison():
    f,ax=fig("1541    波長が合ったとき、電位差はどれだけ残るか","QD In 30%  ／  直径 16.619 nm・突出高 2.560 nm  ／  WL In 10%・1.0 nm  ／  25 K",1,2,5.95)
    l,r=ax[0]
    ss=a["summary"]
    scan=a["scan"]
    for panel,y,yl in [(l,"nm","遷移波長  (nm)"),(r,"V_drop","頂点 − 底面の電位差  (V)")]:
        panel.plot([s["N"] for s in scan],[s[y] for s in scan],color=blue,lw=2,label="自己無撞着計算")
        for j,k in enumerate(tags[:-1]):
            u=ss[k]
            panel.scatter(u["N"],u[y],s=54,color=colors[j],zorder=5)
            panel.annotate(labels[j]+("  "+str(obs[j]) if panel is l else "  %.3f V"%u[y]),(u["N"],u[y]),xytext=(8,6),textcoords="offset points",fontsize=9.5,color=colors[j])
        panel.set(xlabel="仮定した電子・正孔の対数 N  (対 / QD / 層)",ylabel=yl,xlim=(-.3,8.3))
        panel.axhline(ss["flat"][y],ls="--",color=red,lw=1.4)
    l.text(.1,454,"分極源をゼロにした対照  %.1f nm"%ss["flat"]["nm"],color=red)
    r.text(.1,.046,"分極源ゼロ  ≈ 0 V",color=red)
    l.set_ylim(440,543)
    r.set_ylim(-.08,1.05)
    title(l,"A   基底遷移と波長の目安")
    title(r,"B   507 nm付近でも電位差が残る")
    finish(f,"01_screening","実測値のうち5 mWのみ25 Kの集計表で確認。色点は目安に合わせた計算点。破線は分極電荷を取り除いた独立の対照計算。")
def densities(st,inp,filename,subtitle):
    r=st["summary"]
    data=np.load(p/inp)
    geom=st["metadata"]["geometry"]
    z0=geom["pitch_nm"]+geom["AlGaN_nm"]+1
    f,axs=fig("1541    電子と正孔の局在位置",subtitle,2,3,8.65)
    for row, (car,name,col,cmap) in enumerate([("e1","電子",blue,"Blues"),("h1","正孔",orange,"Oranges")]):
        peak=max(data[k+"/"+car+"_xz"].max() for k in ("dark","cw","flat"))
        for j,k in enumerate(["dark","cw","flat"]):
            panel=axs[row,j]
            info=r[k][car]
            panel.grid(False)
            panel.pcolormesh(data["x"],data["z"]-z0,data[k+"/"+car+"_xz"],vmin=0,vmax=peak,cmap=cmap,shading="flat",rasterized=True)
            xx=np.linspace(-1,1,301)
            panel.plot(xx*geom["D_nm"]/2,geom["h_nm"]*np.sqrt(1-xx**2),lw=1,color=grey)
            for t in (0,-1):panel.axhline(t,lw=.9,color=grey)
            panel.set(xlim=(-14,14),ylim=(-2.5,5.65))
            if row: panel.set_xlabel("x  (nm)")
            if not j:panel.set_ylabel("QD底面基準の z  (nm)")
            panel.text(-13.3,-.72,"WL",fontsize=9,color=navy)
            panel.text(-13.3,-2,"AlGaN",fontsize=9,color=grey)
            panel.text(-13.3,4.6,"QD %.1f%%   WL %.1f%%"%(info["fraction"]["QD"]*100,info["fraction"]["WL"]*100),color=col,fontsize=10,weight="bold")
            title(panel,name+"  ／  "+["低密度","5 mW相当","分極源ゼロ"][j]+"  %.1f nm"%r[k]["nm"])
    finish(f,filename,"y方向積分密度 (nm⁻²)。各行で白 0 から濃色 共通最大値まで。線は公称界面、比率は量子領域全体で積分。表示範囲の外も含む。")
def paths(st,file,key,subtitle):
    t=read(file)
    dat={(j["tag"],j["carrier"]):j for j in t["results"] if j["window"]==[3.5,3.5]}
    f,axs=fig("1541    QD直下から隣のQDへ向かう横方向の経路",subtitle,2,2,9.65)
    ax,b,c,d=axs.flat
    for a1,tit in zip([ax,b,c,d],["A   QD基底準位から局所サブバンドまで","B   サブバンド状態のWL内確率","C   正孔の隣接QDへの移動係数  k / ν","D   直接透過の指数と伝達行列の比較"]):title(a1,tit)
    for car,col,nm in [("e",blue,"電子"),("h",orange,"正孔")]:
        j=dat["cw",car]
        x=[u["x"] for u in j["traces"]]
        ax.plot(x,[(u["sub_eV"]-j["E0"])*1000 for u in j["traces"]],".-",color=col,label=nm+"  最大 %.0f meV"%(j["offset"]*1000))
        b.plot(x,[u["WL"]*100 for u in j["traces"]],".-",color=col,label=nm)
        d.semilogy([1000*u["lead_kinetic_eV"] for u in j["wkb"]],[u["ratio"] for u in j["wkb"]],"o-",color=col,label=nm)
    for panel in [ax,b]:
        panel.set_xlabel("QD中心からの距離 x  (nm)")
        panel.axvline(23,color=grey,ls=":")
        panel.axvline(st["metadata"]["geometry"]["D_nm"]/2,color=grey,ls=":")
        panel.legend(ncol=2,loc="upper center")
    b.axhline(50,ls="--",color=grey,lw=1)
    ax.set(ylabel="準位差  (meV)",ylim=(0,1.3*max(dat["cw",k]["offset"]*1000 for k in ["e","h"])))
    b.set(ylabel="WL内の積分確率  (%)",ylim=(0,106))
    for k,col,tit in [("dark",navy,"低密度"),("cw",green,"5 mW相当"),("flat",red,"分極源ゼロ")]:
        temp=dat[k,"h"]["temperature"]
        c.semilogy([u["T"] for u in temp],[u["target_equal_capture_no_loss"] for u in temp],"o-",color=col,label=tit)
    c.set(xlabel="熱因子に代入した温度  (K)",ylabel="移動率 / 試行頻度")
    c.legend(loc="lower right")
    d.axhline(1,ls="--",color=grey)
    d.set(xlabel="仮想的な入射側の運動エネルギー  (meV)",ylabel="WKB指数 / 行列法の透過率")
    d.legend()
    finish(f,key,"A・B・D は5 mW相当。C は25 Kの障壁を固定し、損失なし・2個のQDへ等確率で再捕獲を仮定。D は熱移動とは別の1次元検算。")
def compare(b):
    f,ax=fig("1541    同じ波長でも、正孔の居場所は変わる","25 K  ／  A  In 30%・励起対数を調整        B  In 40%・残留分極を調整（CWは1対を仮定）",2,2,9.3)
    l,r,h,pred=ax.flat
    X=np.arange(4)
    title(l,"A   ピーク波長との照合")
    title(r,"B   QD内の基底状態の確率")
    title(h,"C   QD中心軸の電位差")
    title(pred,"D   5 mWを補間に使わない場合")
    l.scatter(X,obs,s=83,marker="x",lw=2,color=navy,zorder=5,label="実測・概数")
    for i,(st,col,nm) in enumerate([(a,blue,"A"),(b,orange,"B")]):
        rr=[st["summary"][k] for k in tags[:-1]]
        l.plot(X,[u["nm"] for u in rr],color=col,lw=1.8,ls="--" if i else "-",marker="o",ms=10-i*4,markerfacecolor="white",label=nm)
        h.plot(X,[u["V_drop"] for u in rr],"o-",color=col,label=nm)
        for j,key in enumerate(["e1","h1"]):
            pct=[u[key]["fraction"]["QD"]*100 for u in rr]
            r.plot(X,pct,color=col,lw=1.6,marker=["s","o"][j],ls=["--","-"][j],label=nm+[" 電子"," 正孔"][j])
        pw=st["power"] if i else read("power.json")
        for j,k in enumerate(["linear","log"]):
            v=pw[k]["result"]["nm"]
            pred.scatter(j+(i-.5)*.14,v,color=col,s=62,zorder=5,label=nm if not j else None)
            pred.annotate("%.2f"%v,(j+(i-.5)*.14,v),xytext=((1 if i else -1)*9,3),ha="left" if i else "right",textcoords="offset points",color=col,fontsize=10)
    pred.axhline(514.8,color=navy,ls="--",lw=1.3,label="5 mW  514.8 nm")
    pred.set(xticks=[0,1],xticklabels=["光強度で線形","光強度の対数で線形"],xlim=(-.49,1.49),ylim=(508,521),ylabel="予測候補  (nm)")
    pred.legend(loc="upper center",ncol=3)
    h.set(ylabel="頂点 − 底面  (V)",ylim=(-.06,1.15))
    r.set(ylabel="QD内確率  (%)",ylim=(0,124))
    l.set(ylabel="基底遷移  (nm)",ylim=(503,538))
    for panel in [l,h,r]:
        panel.set(xticks=X,xticklabels=labels[:-1],xlim=(-.23,3.23))
        panel.legend(ncol=4,loc="upper center",columnspacing=1)
    finish(f,"04_compare","A〜C は各波長を使って条件を調整。D は1、10 mWから駆動条件を補間した感度。モデル選択時に5 mWを既知のため、独立検証は未実施。")
def diag(b):
    f,ax=fig("1541    計算の収束とWL判定の確認","自己無撞着反復の電位残差、QD中央を通る縦方向密度と、QD外のWLで使った計算窓",2,2,9.7)
    l,r,h,e=ax.flat
    title(l,"A   反復ごとの最大電位残差")
    title(r,"B   5 mW相当の z 方向分布")
    title(h,"C   正孔の局所状態  ／  B・5 mW相当")
    title(e,"D   電子の局所状態  ／  B・5 mW相当")
    for i,(st,c,fn) in enumerate([(a,blue,"fields.npz"),(b,orange,"condition.npz")]):
        state=st["summary"]["cw"]
        cand=[u for u in st["scan"] if u["N"]==state["N"]]
        trace=state if i else cand[0]
        H=np.array(trace["history"])[:,0]
        l.semilogy(np.arange(1,len(H)+1),H,"o-",color=c,label=["A 最終探索","B 報告点"][i])
        d=np.load(p/fn)
        z=d["z"]
        for j,k in enumerate(["e1","h1"]):
            r.plot((z[:-1]+z[1:])/2-15.6853407053,d["cw/"+k+"_z"],color=c,ls="--" if not j else "-",label=["A","B"][i]+[" 電子"," 正孔"][j])
    l.axhline(2e-7,color=navy,ls="--",label="収束基準")
    l.set(xlabel="反復番号",ylabel="最大電位残差  (V)")
    r.axvspan(-1,0,color=grey,alpha=.15)
    r.set(xlim=(-3.5,5.2),xlabel="QD底面基準の z  (nm)",ylabel="確率密度  (1/nm)")
    l.legend();r.legend(ncol=2)
    tt=read("conditional_transport.json")
    for car,panel in [("h",h),("e",e)]:
        for j,u in enumerate([t for t in tt["results"] if t["tag"]=="cw" and t["carrier"]==car]):
            tr=u["traces"][-1];z=np.array(tr["z"])
            panel.stairs(np.array(tr["cell_weight"])/np.diff(z),z-15.6853407053,baseline=0,color=[grey,green,orange][j],lw=1.6,label="下%.1f・上%.1f nm  WL %.1f%%"%(*u["window"],100*tr["WL"]))
        panel.axvspan(-1,0,color=grey,alpha=.15)
        panel.set(xlabel="QD底面基準の z  (nm)",ylabel="確率密度  (1/nm)")
        panel.legend(loc="upper right",fontsize=8.8)
        panel.set_ylim(0,panel.get_ylim()[1]*1.45)
    finish(f,"07_checks","灰色の領域がWL。C・D は周期セル端に最も近い外側の列。窓の上下端は最寄りの格子に設定。計算した全セルを表示。")
if __name__=="__main__":
    comparison()
    densities(a,"fields.npz","02_density","In 30%  ／  電子は基底、正孔は最高価電子帯の縮退2状態平均。WLのうちQD直下と外側を分けて積分。")
    paths(a,"transport.json","03_path","In 30%  ／  46 nm周期、端間 29.381 nm  ／  縦方向の切り出しはWLの上下各3.5 nm")
    b=read("condition.json")
    compare(b)
    densities(b,"condition.npz","05_density","In 40%  ／  直径 21.686 nm・突出高 3.675 nm  ／  低密度でも分極源の75%を相殺する背景を仮定。")
    paths(b,"conditional_transport.json","06_path","In 40%  ／  46 nm周期、端間 24.314 nm  ／  縦方向の切り出しはWLの上下各3.5 nm")
    diag(b)
