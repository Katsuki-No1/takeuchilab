from al_profiles import OUT,pick,np,json,sha
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
for f in ["meiryo.ttc","meiryob.ttc"]:
    fm.fontManager.addfont('/mnt/c/Windows/Fonts/'+f)
navy='#162D4B';blue='#1C6395';green='#008574';orange='#C95527';grey='#52677E'
cols=[blue,green,orange]
mpl.rcParams.update({'font.family':'Meiryo','font.size':10.5,'axes.unicode_minus':False,'axes.edgecolor':'#C8D5DE','axes.spines.top':False,
'axes.spines.right':False,'axes.labelcolor':grey,'text.color':navy,'xtick.color':grey,'ytick.color':grey,'axes.axisbelow':True,
'axes.titleweight':'bold','axes.titlesize':12,'legend.frameon':False,'legend.fontsize':9})
p=OUT/'visualize';p.mkdir(exist_ok=True)
raw=json.loads((OUT/'profiles.json').read_text())
sim=json.loads((OUT/'branching.json').read_text())
assert sim['profiles_sha']==sha(OUT/'profiles.json')
cases=raw['cases'];obs=raw['measured'];r=sim['results']
def make(title,sub):
    f,ax=plt.subplots(2,2,figsize=(12.6,8.75))
    f.subplots_adjust(top=.813,bottom=.116,left=.08,right=.966,wspace=.255,hspace=.54)
    f.text(.05,.938,title,weight='bold',fontsize=17)
    f.text(.05,.893,sub,color=grey)
    for a in ax.flat:a.grid(True,axis='y',color='#E3EAF1',lw=.8)
    return f,list(ax.flat)
def finish(f,tag,note):
    f.text(.05,.024,note,fontsize=9.6,color=grey)
    f.savefig(p/(tag+'.png'),dpi=130,facecolor='white')
    plt.close(f)
def titles(ax,tt):
    for a,t in zip(ax,tt):a.set_title(t,loc='left',pad=10)
labels=['Al 0%','Al 10%','Al 20%']
def profile():
    f,ax=make('1541の固定構造   ｜   どこまで上がればGaNに出られるか','300 K  ／  残留分極源 40%  ／  上段はQD外のWL、下段はQD中心軸。破線はGaN側の評価範囲の端。')
    titles(ax,['A   WLからの正孔','B   WL付近からの電子（混成に注意）','C   QDからの正孔','D   QDからの電子'])
    for i,a in enumerate(ax):
        origin='W' if i<2 else 'Q'
        c='h' if i%2==0 else 'e'
        end=1 if i<2 else 4.675
        a.axvspan(-3.870197,0,color='#E5EDF7')
        a.axvspan(0,1,color='#FAEACB')
        if i>=2:a.axvspan(1,end,color='#E5F4EE')
        a.axhline(0,color=grey,lw=1)
        for j,(k,data) in enumerate(cases.items()):
            rec=pick(data,c)
            z=np.array(data['z_cells'])-raw['interfaces_nm']['wl']
            v=np.array(rec['profile' if i<2 else 'center_profile'])
            y=(v-rec['U' if i<2 else 'E0'])*1e3
            use=(z>=-6)&(z<=end+2.1)
            a.step(z[use],y[use],where='mid',lw=1.55,color=cols[j],label=labels[j])
            for d in ['up','down']:
                state=rec[origin][d]
                J=state['peak']
                a.scatter(z[J],y[J],marker='^',s=33,color=cols[j],zorder=5)
        for x in [-3.870197-1.5,end+1.5]:a.axvline(x,color=grey,ls='--',lw=.8)
        a.set(xlim=(-6,end+2.1),xlabel='WL下面を原点とする z  (nm)',ylabel='出発準位からの差  (meV)')
        lo,hi=a.get_ylim();a.set_ylim(lo,hi+.21*(hi-lo));a.legend(ncol=3,loc='upper center')
    finish(f,'01_profiles','淡青は挿入区間（Al 0%はGaN）、黄はWL、緑はQD。三角は上下それぞれの最大点。負の値も残し、速度計算では負の障壁を0とした。')
def comparison():
    f,ax=make('AlGaN挿入層と熱脱出   ｜   実測と固定構造の計算を分けて比較','左は別々に成長した3試料のCWPL。右は1541のQD形状・組成を固定し、Al組成だけを変えた300 Kの計算。')
    titles(ax,['A   実測  ／  50 Kを基準とした積分発光','B   計算  ／  WLから正孔が出る障壁','C   実測  ／  室温で残る積分発光','D   計算  ／  QDに生じた対が熱脱出で失われる割合'])
    a,b,c,d=ax
    for j,(sample,t) in enumerate(obs.items()):
        x=np.array(t['temperature_K']);y=np.array(t['relative_percent_at_50K'])
        a.semilogy(x[1:],y[1:],'.-',color=cols[j],label=sample+'  '+labels[j])
        a.scatter(x[0],y[0],facecolors='none',edgecolors=cols[j],s=30)
        c.bar(j,y[-1],width=.6,color=cols[j])
        c.text(j,y[-1]+.11,'%.2f%%'%y[-1],color=cols[j],ha='center',weight='bold')
    a.axvline(50,color=grey,lw=.8,ls='--')
    a.set(xlabel='温度  (K)',ylabel='積分発光 / 50 Kの積分発光  (%)',ylim=(1.6,250))
    a.legend(ncol=3,loc='upper center',columnspacing=.8,handlelength=1.2)
    c.set(xticks=range(3),xticklabels=[k+'\n'+l for k,l in zip(obs,labels)],ylabel='300 K / 50 K  (%)',ylim=(0,4.65))
    for j,(kind,title,color) in enumerate([('up','上側 GaN',blue),('down','下側 GaN',orange)]):
        yy=[1000*pick(q,'h')['W'][kind]['barrier'] for q in cases.values()]
        xx=np.arange(3)+(j-.5)*.36
        b.bar(xx,yy,width=.32,color=color,label=title)
        for x0,y0 in zip(xx,yy):b.text(x0,y0+6,'%.0f'%y0,color=color,ha='center',fontsize=9)
    b.set(xticks=range(3),xticklabels=labels,ylabel='障壁  (meV)',ylim=(0,1.3*b.get_ylim()[1]));b.legend(ncol=2,loc='upper center')
    for j,k in enumerate(r):
        d.semilogx(sim['rho'],100*(1-np.array(r[k]['curve'])),lw=2,color=cols[j],label=labels[j],ls=['-','--','-.'][j])
    d.set(xlabel='試行頻度 / QD内の全再結合率（仮定）',ylabel='熱脱出による損失確率  (%)',ylim=(-3,117))
    d.legend(ncol=3,loc='upper center')
    finish(f,'02_loss','白抜きは各試料の最低温度。D はGaN到達後の戻りなし、上下とWL経路を含む。実測へのフィットはなく、右下の横軸は未確定。')
def checks():
    f,ax=make('計算の前提を変えたときの感度','300 K。分極源を変えた上段はWL部分のみ再評価。下段は分極源40%の3D計算と同一の出発準位を使用。')
    titles(ax,['A   WL正孔から下側GaNへの障壁','B   WL正孔がQDに戻る分岐確率','C   QDの対を失う有効速度 / 試行頻度','D   50 K規格化前のCWPL積分発光（実測）'])
    a,b,c,d=ax
    for j,(k,data) in enumerate(cases.items()):
        x=np.array(raw['scales'])*100
        a.plot(x,[pick(data,'h',s=s)['W']['down']['barrier']*1000 for s in raw['scales']],'o-',color=cols[j],label=labels[j])
        b.plot(x,[f['result']['h']['return_Q']*100 for f in r[k]['field']],'o-',color=cols[j],label=labels[j])
        for i,key in enumerate(['standard','no_down','only_down_varies','no_e_WL']):
            c.scatter(i+(j-1)*.115,r[k][key]['total'],s=56,color=cols[j],label=labels[j] if i==0 else None)
    for panel in [a,b]:
        panel.set_xlabel('元の分極源に対する残留分  (%)');panel.legend(ncol=3,loc='upper center')
    a.set_ylabel('下側の障壁  (meV)');a.set_ylim(0,1.24*a.get_ylim()[1])
    b.set(ylabel='QDへの再捕獲  (%)',ylim=(0,118))
    c.set_yscale('log')
    c.set(xticks=list(range(4)),xticklabels=['全経路','下側遮断','下側だけ変更','電子のWLなし'],ylabel='有効損失率 / 試行頻度',xlim=(-.4,3.4))
    c.legend(ncol=3,loc='upper center');c.set_ylim(c.get_ylim()[0],c.get_ylim()[1]*2.3)
    for j,(k,t) in enumerate(obs.items()):
        d.plot(t['temperature_K'],t['integrated_intensity_au'],'.-',color=cols[j],label=k)
    d.axvline(50,color=grey,ls='--',lw=1);d.set(xlabel='温度  (K)',ylabel='積分発光  (a.u.)')
    d.legend(ncol=3,loc='upper center');d.set_ylim(0,d.get_ylim()[1]*1.26)
    finish(f,'03_controls','「下側だけ変更」はAl 0%から下方向の脱出速度だけを置換。再捕獲には上下のGaNへの熱脱出を考慮。WL自体の非放射損失は未導入。')
def split():
    f,ax=make('下側をふさぐと、正孔はどこへ向かうか','1541の形状を固定した300 Kの試算。左はWLに入った正孔を100%とした内訳。右はQDに生じた電子・正孔の対を起点にした評価。')
    titles(ax,['A   分極源 40%  ／  WLからの行き先','B   熱損失の比較  ／  試行頻度が再結合率の1万倍の例','C   分極源 約15%  ／  強い遮蔽を仮定した場合','D   熱脱出だけで実測の温度消光を説明できるか'])
    a,b,c,d=ax
    X=np.arange(3)
    for panel,idx in [(a,3),(c,1)]:
        base=np.zeros(3)
        for key,label,col in [('return_Q','QDに戻る',green),('W_up','上側GaN',blue),('W_down','下側GaN',orange)]:
            y=np.array([100*row['field'][idx]['result']['h'][key] for row in r.values()])
            panel.bar(X,y,bottom=base,width=.66,color=col,label=label)
            for x,h,lo in zip(X,y,base):
                if h>=6.5:panel.text(x,lo+h/2,'%.1f%%'%h,color='white',fontsize=9.5,weight='bold',ha='center',va='center')
                if key=='W_down' and h<6.5:panel.text(x,102,'下 %.3g%%'%h,color=orange,fontsize=9.5,ha='center')
            base+=y
        panel.set(xticks=X,xticklabels=labels,ylim=(0,129),ylabel='WL正孔の分岐  (%)')
        panel.legend(ncol=3,loc='upper center',columnspacing=1.1,handlelength=1.3)
    for i,(key,label,col) in enumerate([('standard','全経路',blue),('only_down_varies','下側の障壁だけ変更',orange)]):
        y=np.array([100*(1-row[key]['normalized_at_1e4']) for row in r.values()])
        x=X+(i-.5)*.37
        b.bar(x,y,.34,color=col,label=label)
        for pos,num in zip(x,y):b.text(pos,num+.07,'%.3f'%num,color=col,fontsize=9,ha='center')
    b.set(xticks=X,xticklabels=labels,ylim=(0,3.6),ylabel='熱脱出で失う対  (%)');b.legend(loc='upper center',ncol=2)
    for i,(key,label,col) in enumerate([('measured','実測CWPL',navy),('if_1537_reference','1537に合わせた熱脱出のみ',orange)]):
        y=np.array([100*row[key] for row in sim['escape_only_consistency'].values()])
        xx=X+(i-.5)*.34
        d.bar(xx,y,.31,color=col,label=label)
        for pos,num in zip(xx,y):d.text(pos,num+1,'%.2f'%num,color=col,fontsize=9,ha='center')
    d.legend(loc='upper center',ncol=2,columnspacing=1,handlelength=1)
    d.set(xticks=X,xticklabels=['1537  /  0%','1541  /  10%','1542  /  20%'],ylim=(0,55),ylabel='300 K / 50 K  (%)')
    finish(f,'04_branching','B と D は分極源40%。B の速度比は例示、D は1537の実測値から決めた共通の速度比。D の試料間には形状や組成の違いも含まれる。')
profile();comparison();checks();split()
