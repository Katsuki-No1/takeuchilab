import json,numpy as np
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt,font_manager as fm
from matplotlib.lines import Line2D
from matplotlib.ticker import ScalarFormatter
from check import out,sha,manifest
for n in ('meiryo.ttc','meiryob.ttc'):fm.fontManager.addfont('/mnt/c/Windows/Fonts/'+n)
navy='#182F47';gray='#566C7E';blue='#1562A0';red='#BE412D';teal='#087A6A';pink='#AB4177';amber='#B95A02'
mpl.rcParams.update({'font.family':'Meiryo','font.size':10,'axes.unicode_minus':False,'axes.edgecolor':'#D4DDE5',
 'axes.labelcolor':gray,'text.color':navy,'xtick.color':gray,'ytick.color':gray,'axes.spines.top':False,'axes.spines.right':False,
 'axes.axisbelow':True,'axes.titleweight':'bold','axes.titlesize':11.5,'legend.frameon':False,'legend.fontsize':9})
viz=out/'visualize';viz.mkdir(exist_ok=True)
q=json.loads((out/'checks.json').read_text())
assert sha(out/'check.py')==q['code'] and sha(manifest)==q['input']
g=q['series'];z=np.load(out/'points.npz')
names=['1537','1541','1542'];series=['May','July'];label=['1 µs','500 ns（7月）']
def title(s):return s+'   |   Al '+str(10*names.index(s))+'%'
def start(head,sub,n=2):
    f,ax=plt.subplots(n,3,figsize=(13.5,n*3.16+1.6))
    f.subplots_adjust(left=.076,right=.976,top=1-1.38/f.get_figheight(),bottom=.93/f.get_figheight(),wspace=.24,hspace=.42)
    f.text(.038,1-.39/f.get_figheight(),head,weight='bold',fontsize=17)
    f.text(.039,1-.72/f.get_figheight(),sub,color=gray,fontsize=10.5)
    for a in ax.flat:a.grid(axis='y',lw=.7,color='#DFE8F0')
    return f,ax
def end(f,file,note):
    f.text(.04,.155/f.get_figheight(),note,color=gray,fontsize=9)
    f.savefig(viz/(file+'.png'),dpi=125);plt.close(f)
def compare():
    f,ax=start('長寿命成分の積分発光はどれだけ残るか','全波長の二指数近似。各成分の0〜250 nsの面積を、同じ成分の100 Kを100%として比較。縦軸は対数目盛。')
    for j,s in enumerate(names):
        for i,mo in enumerate(series):
            a=ax[i,j];d=g[s+'/'+mo];y=np.array(d['middle']['bi']['percent']);x=np.arange(100,201,25)
            a.set_title(title(s)+'   '+label[i],loc='left')
            a.axhline(100,ls=':',color=gray,lw=1.1)
            for l,c,lab,mark in [(0,blue,'短寿命','o'),(1,red,'長寿命','s')]:
                a.plot(x,y[:,l],marker=mark,color=c,label=lab,lw=1.85,ms=5)
                a.annotate('%.1f%%'%y[-1,l],xy=(202,y[-1,l]),xytext=(2,(2 if l==0 else -3)),textcoords='offset points',va='center',color=c,weight='bold',fontsize=9)
            a.set(xlim=(96,231),xticks=x,yscale='log',ylim=(7,340),yticks=[10,20,50,100,200])
            a.yaxis.set_major_formatter(ScalarFormatter());a.minorticks_off()
            if j==0:a.set_ylabel('積分発光 / 100 K   (%)')
            if i==1:a.set_xlabel('温度  (K)')
            if i==0 and j==0:a.legend(loc='upper right',ncol=2)
    end(f,'01_components','各点は別々の画像。1542の7月系列は125→150 Kで両成分が増加。速い・遅い減衰成分がそれぞれ固有のQD群に対応するかは未確定。')
def waves():
    f,ax=start('短波長と長波長で減衰の速さは違うか','全波長和のピーク後10〜250 nsを、各波長帯で単一指数＋定数に近似。色帯は比較した中温域。')
    for j,s in enumerate(names):
        for i,mo in enumerate(series):
            a=ax[i,j];d=g[s+'/'+mo];u=d['rows'];x=[r['T'] for r in u];e=d['edges']
            a.set_title(title(s)+'   '+label[i],loc='left')
            a.axvspan(100,200,color='#EAF2F6')
            for l,c,mark in [(0,blue,'o'),(1,gray,'^'),(2,red,'s')]:
                a.plot(x,[r['bands']['tau'][l] for r in u],marker=mark,color=c,label='%s–%s nm'%(e[l],e[l+1]),lw=1.55 if l!=1 else 1.,ls=':' if l==1 else '-',ms=4)
            a.set(xlim=(0,310),xticks=[10,50,100,150,200,250,300],ylim=(0,188))
            if j==0:a.set_ylabel('実効寿命  (ns)')
            if i==1:a.set_xlabel('温度  (K)')
            a.legend(loc='upper right',fontsize=8.2,handlelength=1.2,labelspacing=.18)
    end(f,'02_bands','波長帯は試料ごとに固定。20 nm幅の各帯に複数の発光状態が入り得る。長波長側が遅いことだけからQD間の再捕獲は決まらない。')
def rates():
    f,ax=start('同じ非放射速度が加わる場合との比較','上段は長波長と短波長の寿命差。下段は50 Kからの減衰速度の増分を引き算。共通の追加速度だけなら下段がゼロ。')
    for j,s in enumerate(names):
        for i,mo in enumerate(series):
            d=g[s+'/'+mo];u=[r for r in d['rows'] if 100<=r['T']<=200];x=np.array([r['T'] for r in u])
            for l in [0,1]:
                a=ax[l,j]
                if i==0:a.axhline(0,lw=1,color=gray,ls='--')
                if l==0:a.set_title(title(s),loc='left')
                y=np.array([r['bands']['tau'] if l==0 else r['dk'] for r in u]);y=y[:,-1]-y[:,0]
                lo,hi=np.array([r['bands']['red_minus_blue'] if l==0 else r['dk_RB'] for r in u]).T
                c=[teal,pink][i];xx=x+(i-.5)*4
                a.vlines(xx,lo,hi,color=c,lw=1.2)
                a.plot(xx,y,'o-' if i==0 else 's--',color=c,label=label[i],ms=4,lw=1.4)
                a.set(xlim=(92,208),xticks=x,ylim=(-38,91) if l==0 else (-16,16))
                if j==0:a.set_ylabel('長波長 − 短波長  (ns)' if l==0 else 'Δk 長波長 − Δk 短波長  (µs⁻¹)')
                if l==1:a.set_xlabel('温度  (K)')
        if j==1:ax[0,j].legend(loc='upper right',ncol=2)
    end(f,'03_rates','縦線は波形残差のブロック再標本化300回による中央95%の範囲。実験間の系統差は含まない。重なりを避けるため表示だけ±2 K移動。')
def full():
    f,ax=start('温度域・成分の分け方による違い','上段は全波長の二指数近似の時定数。下段は成分分解を使わずに時間積算した信号。灰色部分は100〜200 K。')
    for j,s in enumerate(names):
        for i,mo in enumerate(series):
            d=g[s+'/'+mo];u=d['rows'];x=[r['T'] for r in u]
            for l in [0,1]:
                a=ax[l,j]
                if i==0:a.axvspan(100,200,color='#EAF2F6')
                if l==0:
                    a.set_title(title(s),loc='left');y=np.array([r['bi']['val'][:2] for r in u])
                    a.set(xlim=(0,310),xticks=[10,50,100,150,200,250,300],ylim=(0,193))
                    for b in [0,1]:
                        a.plot(x,y[:,b],color=[blue,red][b],ls=['-','--'][i],marker=['o','s'][i],ms=4,label=['短','長'][b]+' '+label[i],lw=1.4)
                    if j==0:a.set_ylabel('時定数  (ns)')
                    if j==1 and i==1:a.legend(loc='upper right',ncol=2,fontsize=8)
                else:
                    y=np.array(d['middle']['gates']['percent']);cols=[blue,red]
                    for b in [0,1]:a.plot(np.arange(100,201,25),y[:,b],color=cols[b],ls=['-','--'][i],marker=['o','s'][i],ms=4,label=['前半','後半'][b]+' '+label[i],lw=1.4)
                    a.set(xlim=(95,205),xticks=np.arange(100,201,25),yscale='log',ylim=(7,370),yticks=[10,20,50,100,200,300],xlabel='温度  (K)')
                    a.yaxis.set_major_formatter(ScalarFormatter());a.minorticks_off()
                    if j==0:a.set_ylabel('時間積算 / 100 K  (%)')
                    if j==1 and i==1:a.legend(loc='upper right',ncol=2,fontsize=8)
    end(f,'04_gates','前半0〜20 ns未満、後半20〜200 ns。各時間帯の100 Kで規格化。両方の時間帯に短・長寿命成分が混ざる。上段の高温や1542の75 Kは不確かさに注意。')
def jump():
    f,ax=start('1542   |   125 Kから150 Kへの変化を点検','全波長和。左から減算前、背景減算後、二指数の各積分強度。上段1 µs、下段500 ns。測定系列間の生カウントは直接比べない。')
    for i,mo in enumerate(series):
        d=g['1542/'+mo];u=d['rows'];a,b,c=ax[i]
        a.set_title('測定信号   '+label[i],loc='left');b.set_title('背景減算後の波形',loc='left');c.set_title('積分強度の変化',loc='left')
        for t,col in [(125,teal),(150,pink)]:
            r=next(r for r in u if r['T']==t);k=r['tag']+'/';x=z[k+'t']
            a.plot(x,z[k+'v']/1000,color=col,label=str(t)+' K');a.axhline(r['mean_V']/1000,ls=':',color=col)
            b.plot(x,z[k+'V']/1000,color=col);b.axhline(r['bi']['C']/1000,ls=':',color=col)
            a.scatter(x[z[k+'ref']],z[k+'v'][z[k+'ref']]/1000,s=6,color=col)
        a.set(xlim=(-185,530 if i==0 else 300),xlabel='ピーク後  (ns)',ylabel='全波長和  (千カウント)');a.legend()
        b.set(xlim=(-15,265),xlabel='ピーク後  (ns)',ylabel='全波長和  (千カウント)')
        for m,col in enumerate([blue,red]):
            c.plot(np.arange(100,201,25),np.array(d['middle']['bi']['percent'])[:,m],'o-',color=col,label=['短寿命','長寿命'][m])
        c.set(xlabel='温度  (K)',ylabel='積分発光 / 100 K  (%)',ylim=(0,290),xticks=[100,125,150,175,200]);c.legend()
    end(f,'05_1542','左の点線は参照区間の平均。中央の点線は背景減算後に二指数近似した定数項。500 nsの参照はピーク前80〜20 ns、1 µsは保存時刻950〜990 ns。')
def traces(key):
    h=g[key];u=h['rows'];n=len(u);s,mo=key.split('/')
    f,A=plt.subplots(n,6,figsize=(20.8,n*1.95+1.5))
    f.subplots_adjust(left=.052,right=.982,top=.928,bottom=.046,hspace=.52,wspace=.31)
    f.text(.03,.968,title(s)+'    '+label[series.index(mo)]+'    |    生の全波長和から寿命と積分強度まで',fontsize=17,weight='bold')
    f.text(.03,.948,'各行の縦軸は別尺度。第1列は保存時刻、時間窓は全波長和の最大位置からの相対時刻。データは負値も保持。灰色は定数、橙は近似の和。',color=gray)
    for row,(q0,q1,q2,q3,q4,q5) in zip(u,A):
        for a in [q0,q1,q2,q3,q4,q5]:a.tick_params(labelsize=8);a.grid(axis='y',lw=.55,color='#DEE6EF')
        k=row['tag']+'/';v=lambda name:z[k+name];t=v('t');p=v('two');m=v('common');x=v('time');w=v('wave')
        q0.set_ylabel(str(row['T'])+' K',fontsize=11,weight='bold')
        q0.plot(x,v('v'),color=blue,lw=.85);q0.scatter(row['t0'],v('v').max(),c=red,s=12)
        q0.scatter(x[v('ref')],v('v')[v('ref')],color=teal,s=5);q0.axhline(row['mean_V'],color=teal,lw=.8,ls=':')
        q0.text(.02,.93,'V %.1f\n/640 = %.3f'%(row['mean_V'],row['scalar']),transform=q0.transAxes,fontsize=7,va='top')
        q1.plot(w,v('spec'),color=navy,lw=.7)
        q2.axvspan(10,250,color='#EEF4F7')
        for l,col in enumerate([blue,gray,red]):
            lo,hi=h['edges'][l:l+2];q1.axvspan(lo,hi,color=col,alpha=.15)
            q2.plot(t,v('y')[l],'.',ms=1.4,color=col,alpha=.6)
            q2.plot(t[m],v('band_fit')[l],color=col,lw=1.25)
        q2.set_xlim(-20,270)
        q3.plot(t,v('V'),color=navy,lw=.9)
        for l,col in enumerate([blue,red]):
            q3.axvspan([0,20][l],[20,200][l],color=col,alpha=.12)
        q3.axvline(80,ls=':',color=gray);q3.axvline(250,ls=':',color=gray)
        q3.set_xlim(-100,300);q3.axhline(0,color=gray,lw=.8)
        q4.plot(t[p],v('V')[p],'.',ms=2.1,color=navy)
        c=row['bi']['C'];fit=v('parts').sum(0)+c
        for y,col in zip(v('parts'),[blue,red]):q4.plot(t[p],y,color=col,lw=1)
        q4.axhline(c,color=gray,lw=.9);q4.plot(t[p],fit,color=amber,lw=1.2)
        q5.plot(t[p],v('V')[p]-fit,color=pink,lw=.8);q5.axhline(0,color=navy,lw=.7)
    for a,t in zip(A[0],['生V・最大点・背景','10〜250 ns 積算スペクトル','3帯域・単一指数＋定数','全波長の時間窓','二指数＋定数 0〜250 ns','二指数の残差']):a.set_title(t,fontsize=10)
    for a,t in zip(A[-1],['時刻 (ns)','波長 (nm)']+['ピーク後 (ns)']*4):a.set_xlabel(t,fontsize=8)
    f.text(.03,.009,'緑点は'+('保存時刻950〜990 ns' if mo=='May' else 'ピーク前80〜20 ns')+'。第4列は0〜20 ns未満と20〜200 ns、縦点線は80 nsと250 ns。第5列の青・赤は定数を含まない各成分。',color=gray)
    f.savefig(viz/('trace_'+s+'_'+mo+'.png'),dpi=94);plt.close(f)
if __name__=='__main__':
    compare();waves();rates();full();jump()
    for k in g:traces(k)
