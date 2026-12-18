"""Saved arrays only. 50 K is a normalization anchor, never a prediction."""
from pathlib import Path
from decay import ROOT,OUT,sha
import numpy as np,json
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
for path in ['meiryo.ttc','meiryob.ttc']:
    fm.fontManager.addfont('/mnt/c/Windows/Fonts/'+path)
navy='#152D48';teal='#087D71';blue='#1565A2';orange='#BF501F';gray='#54697D';rose='#9C3968'
mpl.rcParams.update({'font.family':'Meiryo','font.size':11,'axes.unicode_minus':False,'axes.edgecolor':'#CCD9E2','axes.spines.top':False,
    'axes.spines.right':False,'axes.labelcolor':gray,'text.color':navy,'xtick.color':gray,'ytick.color':gray,'axes.axisbelow':True,
    'axes.titleweight':'bold','axes.titlesize':12.5,'legend.frameon':False,'legend.fontsize':9.6})
out=OUT/'visualize';out.mkdir(exist_ok=True)
raw=json.loads((OUT/'comparison.json').read_text())
for f,h in raw['sha'].items():assert sha(ROOT/f)==h
the=raw['samples'];m=the['1541'];T=np.array(raw['T'])
dat=json.loads((OUT/'decay.json').read_text())['data']
z=np.load(OUT/'traces.npz')
def make(title,sub,h=8.45):
    f,axs=plt.subplots(2,2,figsize=(13.3,h))
    f.subplots_adjust(left=.085,right=.969,top=.817,bottom=.12,wspace=.25,hspace=.54)
    f.text(.054,.93,title,fontsize=18,weight='bold')
    f.text(.054,.876,sub,color=gray)
    for a in axs.flat:a.grid(True,axis='y',color='#E2EAF1',lw=.85)
    return f,list(axs.flat)
def head(a,t):a.set_title(t,loc='left',pad=10)
def finish(f,title,note):
    f.text(.054,.024,note,fontsize=9.6,color=gray)
    f.savefig(out/(title+'.png'),dpi=128,facecolor='white')
    plt.close(f)
def xaxis(ax,ylabel,ylim=None):
    ax.set(xlim=(40,310),xticks=[50,100,150,200,250,300],xlabel='温度  (K)',ylabel=ylabel)
    if ylim:ax.set_ylim(*ylim)
def ref(a):
    a.axvline(50,ls=':',color=gray,lw=.8)
    a.axvspan(287.5,310,color='#F5E8E0',alpha=.6,zorder=-1)
def main():
    f,(a,b,c,d)=make('1541   ｜   熱脱出だけで説明できなくなる温度','50 Kで各曲線を規格化。300 Kは今回の調整から除外。色の帯は300 Kの測定点。')
    head(a,'A   前回の計算を温度方向に延長した場合')
    a.plot(T,np.array(m['legacy'])*100,'s--',color=orange,label='前回の熱脱出モデル',ms=5)
    a.plot(T,np.array(m['U'])*100,'o-',color=navy,label='実測 CWPL',ms=5)
    a.legend(loc='lower left');ref(a);xaxis(a,'積分発光 / 50 K  (%)',(0,112))
    a.annotate('75 Kで実測は81.1%',(75,m['U'][1]*100),(108,85),arrowprops=dict(arrowstyle='->',color=gray),fontsize=10)
    head(b,'B   消光の原因を限定しない式での予測')
    for k,label,col,marker in [('both','実効消光 + 熱脱出',rose,'s'),('effective','実効消光のみ',teal,'o')]:
        b.semilogy(T[1:],np.array(m['fit'][k]['loo'][1:])*100,marker+'--',ms=4.7,color=col,label=label)
    b.semilogy(T,np.array(m['U'])*100,'.-',color=navy,lw=1.5,label='実測',ms=9)
    b.legend(loc='upper right');ref(b);xaxis(b,'積分発光 / 50 K  (%)',(1.8,140))
    head(c,'C   実測値に対する予測のずれ')
    c.axhspan(-20,20,color='#D9F1E7',zorder=-1);c.axhline(0,lw=1,color=gray)
    for k,col,mo in [('both',rose,'s'),('effective',teal,'o')]:
        c.plot(T[1:],m['fit'][k]['errors'][1:],mo+'-',color=col,ms=5)
    c.text(55,-18,'±20%の目安',color=gray,fontsize=9)
    c.text(300,25,'+20.9%',ha='right',color=teal,fontsize=10,weight='bold')
    ref(c);xaxis(c,'相対誤差  (%)',(-48,37))
    head(d,'D   速度項を追加したときの誤差')
    for j,(key,label,col) in enumerate([('train_rmse_percent','調整した温度',blue),('loo_rmse_percent','外した温度',orange)]):
        x=np.arange(2)+.34*(j-.5);v=[m['fit'][k][key] for k in ['effective','both']]
        d.bar(x,v,width=.31,label=label,color=col)
        for pos,num in zip(x,v):d.text(pos,num+.55,'%.1f%%'%num,ha='center',color=col,weight='bold')
    d.set(xticks=[0,1],xticklabels=['実効消光のみ（2変数）','実効消光 + 熱脱出（3変数）'],ylim=(0,23),ylabel='相対誤差のRMSE  (%)')
    d.legend(ncol=2,loc='upper center')
    finish(f,'01_temperature','A は1537の300 Kを使った既存の速度比。B・C は75〜275 Kの各温度を順に除外し、300 Kは9点から外挿。D は75〜275 Kの9点。')
def paired():
    f,(a,b,c,d)=make('1541   ｜   CWPL強度とTRPL寿命から制約できる範囲','495〜570 nm、全波長和のピーク後10〜250 nsを単一指数と定数で近似。5月と7月の系列は別々に評価。')
    head(a,'A   2回の測定の実効寿命')
    head(b,'B   発光の低下と寿命の短縮の比較')
    head(c,'C   非放射再結合と不可逆脱出の合計')
    head(d,'D   200 Kで熱脱出に割り当てられる上限')
    for j,(mo,col,lab) in enumerate([('May',blue,'5月'),('July',orange,'7月')]):
        rows=m['joint'][mo]
        val=lambda k:np.array([item[k] for item in rows])
        x=val('T');t=val('tau');it=val('tau_interval')
        a.errorbar(x+(j-.5)*3,t,yerr=np.abs(it.T-t),capsize=3,fmt='o-',color=col,label=lab,ms=5)
        b.plot(x,t/t[0]*100,'o--',label=lab+' 寿命',ms=4.5,color=col)
        lower,upper=val('L_per_us').T
        c.fill_between(x,lower,upper,color=col,alpha=.14)
        c.plot(x,upper,'o-',color=col,label=lab,ms=4)
        c.plot(x,lower,':',color=col,lw=1.6)
        rec=next(x for x in rows if x['T']==200)
        alt=rec['alt_meV']
        vals=100*np.r_[list(alt.values()),rec['escape_at_most']]
        ix=np.arange(len(vals))+.36*(j-.5)
        d.bar(ix,vals,color=col,width=.34,label=lab)
        d.text(ix[-1],vals[-1]+(9 if j else 3),'%.2f'%vals[-1],ha='center',fontsize=9,color=col)
    b.plot(T,100*np.array(m['U']),'s-',lw=2.4,color=navy,label='CWPL 強度',ms=4)
    a.legend(ncol=2,loc='upper right');b.legend(loc='lower left')
    c.legend(ncol=2,loc='upper left');d.legend(ncol=2)
    for panel,yl,limits in [(a,'実効寿命  (ns)',(0,123)),(b,'50 Kに対する比  (%)',(0,121)),(c,'合計の損失速度  (µs⁻¹)',(0,34))]:
        ref(panel);xaxis(panel,yl,limits)
    d.set(xticks=range(6),xticklabels=['50','100','150','220','300','前回の経路'],xlabel='比較用の単一活性化エネルギー  (meV)',ylabel='合計損失に占める上限  (%)',ylim=(0,88))
    finish(f,'02_joint','A の誤差棒は波形残差の再標本化。C の帯は50 Kの効率を0〜1とした幅。D は250 Kの全減衰を上限とする条件付き試算で、300 Kは使わない。')
def controls():
    f,(a,b,c,d)=make('3試料   ｜   低温側の消光と予測精度','試料ごとに50 Kで規格化。共通の11温度点を使用。各試料の最低温度点は白抜きで別表示。')
    head(a,'A   規格化前の積分発光（CWPL集計表）');head(b,'B   前回の熱脱出モデルと実測')
    head(c,'C   1温度ずつ除外した実効消光式の相対誤差');head(d,'D   熱脱出の重みを固定し、他の2変数を再調整')
    for j,(key,row) in enumerate(the.items()):
        col=[blue,teal,orange][j];me=row['measurement'];t=me['temperature_K'];y=me['integrated_intensity_au']
        a.plot(t[1:],y[1:],'o-',ms=4,color=col,label=key);a.scatter(t[0],y[0],facecolors='white',edgecolors=col)
        b.semilogy(T,100*np.array(row['U']),'o-',ms=4,color=col)
        b.semilogy(T,100*np.array(row['legacy']),'--',color=col)
        c.plot(T[1:],row['fit']['effective']['errors'][1:],'o-',color=col,ms=4)
        prof=row['rho_profile'];xx=np.array([v['rho'] for v in prof]);yy=[v['train_log_rmse'] for v in prof]
        d.plot(xx,yy,color=col,label=key);d.scatter(0,yy[0],color=col,s=20)
    a.axvline(50,ls=':',color=gray);a.set(xlabel='温度  (K)',ylabel='積分発光  (a.u.)');a.legend(ncol=3,loc='upper right')
    xaxis(b,'積分発光 / 50 K  (%)',(1.4,150));b.text(50,2,'実線は実測、破線は前回モデル',fontsize=9.7)
    c.axhspan(-20,20,color='#D9F1E7',zorder=-1)
    xaxis(c,'相対誤差  (%)',(-37,50));c.axhline(0,lw=.9,color=gray)
    d.set_xscale('symlog',linthresh=10);d.set(xlabel='熱脱出の重み  ρ',ylabel='対数強度のRMSE',xlim=(-1,1.8e10));d.legend()
    finish(f,'03_samples','D は75〜275 Kで評価。点は熱脱出項なし。各試料は独立に調整。300 Kの値を除いても、前回の障壁では低温側の消光を説明できない。')
def highT():
    f,axs=make('1541   ｜   高温側の減衰波形と解析窓','実線は単一指数＋定数。点は495〜570 nmの積算信号。灰色の範囲はフィット窓外。測定系列でカウント尺度は異なる。')
    for i,(T0,mo) in enumerate([(250,'May'),(250,'July'),(300,'May'),(300,'July')]):
        a=axs[i];tag=f'1541/{mo}/{T0}'
        row=next(k for k in dat if k['tag']==tag);ft=row['fit']['common']
        head(a,('5月' if mo=='May' else '7月')+'  ／  %d K    τ = %.1f ns'%(T0,ft['tau']))
        x=z[tag+'/t'];y=z[tag+'/Y'];mask=z[tag+'/common']
        show=(x>=-12)&(x<=290)
        a.plot(x[show],y[show],'.',color=blue if mo=='May' else orange,ms=4)
        a.plot(x[mask],z[tag+'/common_fit'],color=navy,lw=2)
        a.axvspan(-12,10,alpha=.10,color=gray);a.axvspan(250,290,alpha=.10,color=gray)
        a.axhline(ft['c'],ls=':',color=gray);a.set(xlim=(-12,290),xlabel='発光ピークからの時間  (ns)',ylabel='帯域和  (a.u.)')
        a.text(.965,.90,'振幅 / 残差RMS  %.1f'%ft['contrast'],transform=a.transAxes,ha='right')
    finish(f,'04_high_temperature','5月は950〜990 nsのスカラー背景を差し引き、7月は500 ns掃引なので差し引かず定数項をフィット。点線は定数項。CWPLのS/Nとは異なる。')
def diagnostic(s,mo):
    rows=sorted([q for q in dat if q['sample']==s and q['series']==mo],key=lambda x:x['T'])
    may=mo=='May';n=len(rows)
    fig,axes=plt.subplots(n,4,figsize=(16,n*1.88+1.7))
    fig.subplots_adjust(left=.069,right=.974,wspace=.43,hspace=.56,bottom=.053,top=.925)
    fig.text(.035,.969,s+'    '+(('1 µs' if s=='1542' else '5月') if may else '7月')+'系列   ｜   元信号から実効寿命まで',fontsize=18,weight='bold')
    fig.text(.035,.948,'赤点が全波長和の最大位置、緑の帯が積算・近似範囲。Tは温度、時刻はns。各行で縦軸を調整。生のカウントの試料間・系列間比較は行わない。',color=gray)
    for j,u in enumerate(rows):
        a,b,c,e=axes[j];key=u['tag'];v=lambda name:z[key+'/'+name]
        ft=u['fit']['common']
        for ax in (a,b,c,e):
            ax.tick_params(labelsize=8);ax.grid(axis='y',lw=.6,color='#E2EAF1')
        a.plot(v('time'),v('v'),color=blue,lw=.85)
        a.scatter(u['peak'],v('v')[u['peak_index']],s=16,color=orange)
        a.set_ylabel(str(u['T'])+' K',fontsize=11,weight='bold')
        if may:
            use=v('ref')
            a.scatter(v('time')[use],v('v')[use],color=teal,s=5)
            a.axhline(u['mean_v'],color=teal,ls=':',lw=.7)
            a.text(.02,.93,'V平均 %.1f\n/640 = %.3f'%(u['mean_v'],u['scalar']),transform=a.transAxes,fontsize=8,va='top')
        else:a.text(.02,.93,'背景減算なし',transform=a.transAxes,fontsize=8,va='top')
        b.plot(v('wave'),v('spectral_sum'),lw=.85,color=navy)
        b.axvspan(495,570,color=teal,alpha=.11)
        b.axvline(505,color=teal,ls=':',lw=.9);b.set_xlim(470,595)
        c.plot(v('t'),v('Y'),'.',color=blue,ms=1.9)
        c.axvspan(10,250,color=teal,alpha=.11);x=v('t')[v('common')]
        c.plot(x,v('common_fit'),lw=1.6,color=orange)
        c.axhline(ft['c'],ls=':',lw=.9,color=gray)
        c.text(.97,.94,'τ %.1f'%ft['tau'],ha='right',va='top',fontsize=9,transform=c.transAxes)
        e.plot(x,v('Y')[v('common')]-v('common_fit'),lw=.8,color=rose)
        e.axhline(0,lw=.65,color=gray)
    for ax,title,unit in zip(axes[0],['全波長和Vと時間原点','ピーク後10〜250 nsの積算','495〜570 nm帯域和と近似','窓内の残差'],['保存時刻 (ns)','波長 (nm)','ピーク後の時間 (ns)','ピーク後の時間 (ns)']):
        ax.set_title(title,fontsize=11,loc='left',pad=7)
    for ax,unit in zip(axes[-1],['保存時刻 (ns)','波長 (nm)','ピーク後の時間 (ns)','ピーク後の時間 (ns)']):ax.set_xlabel(unit,fontsize=10)
    fig.text(.04,.013,('緑点は950〜990 ns。V平均/640を全画素から差し引いてから波長積分。' if may else '500 ns掃引のため950〜990 nsの参照なし。')+'スペクトルの縦点線は開始505 nmの感度検算用。橙線は単一指数＋定数、横点線は定数項。',color=gray,fontsize=10)
    fig.savefig(out/('trace_'+s+'_'+mo+'.png'),dpi=108);plt.close(fig)
if __name__=='__main__':
    main();paired();controls();highT()
    for s in the:
        for mo in ['May','July']:diagnostic(s,mo)
