"""Plot only the audited stored values."""
from pathlib import Path
import json,numpy as np
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt,font_manager as fm
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
root=Path(__file__).resolve().parent
d=json.loads((root/'audit.json').read_text())['cases']
a=d['Al10'];z=np.array(a['z']);Z=np.array(a['Z'])
for n in ['meiryo.ttc','meiryob.ttc']:fm.fontManager.addfont('/mnt/c/Windows/Fonts/'+n)
blue='#11649E';red='#BF452F';navy='#172D47';teal='#037F6C';gray='#546C81';gold='#AD6317'
mpl.rcParams.update({'font.family':'Meiryo','font.size':10,'axes.unicode_minus':False,'axes.edgecolor':'#D4DDE5','axes.labelcolor':gray,'xtick.color':gray,'ytick.color':gray,'text.color':navy,'axes.spines.top':False,'axes.spines.right':False,'axes.axisbelow':True,'legend.frameon':False,'legend.fontsize':9})
fig=plt.figure(figsize=(13,9.6));gs=fig.add_gridspec(3,2,left=.081,right=.971,top=.838,bottom=.095,hspace=.57,wspace=.24,height_ratios=[.57,1,1])
fig.text(.04,.951,'1541   |   計算領域、分極の符号、n型下地の点検',fontsize=18,weight='bold')
fig.text(.04,.916,'300 Kの既存出力。Al 10%・分極源40%を中心に確認。右下だけは既存のAl組成・電位の感度比較。',fontsize=10.5,color=gray)
A=fig.add_subplot(gs[0,:]);B,C,D,E=[fig.add_subplot(gs[i,j]) for i in (1,2) for j in (0,1)]
colors={'GaN':'#DAE6EF','Barrier_Al10':'#5674A9','WL_In10':'#E7A743','QD_In40':'#139584'}
period=z[-1]-z[0];lo,hi=a['box']['z']
def layers(ax,alpha):
    for n,l,r in a['intervals']:ax.axvspan(l,r,color=colors[n],lw=0,alpha=alpha,zorder=-3)
for shift in [-period,0,period]:
    for n,l,r in a['intervals']:A.axvspan(l+shift,r+shift,.43,.74,color=colors[n],lw=0,alpha=1 if not shift else .44)
for x in z[[0,-1]]:A.axvline(x,color=navy,ls='--',lw=1)
A.plot([lo,hi],[.32,.32],color=red,lw=3)
A.text((lo+hi)/2,.11,'中央の量子領域',ha='center',color=red,fontsize=9)
A.text(z[0]-1,.09,'隣のセル',ha='right',color=gray);A.text(z[-1]+1,.09,'隣のセル',ha='left',color=gray)
A.text(z.mean(),.835,'1セル   48.446 nm',ha='center')
A.set(xlim=(-25,58),ylim=(0,1),yticks=[],xlabel='成長方向 z  (nm)')
A.legend(handles=[Patch(color=c,label=l) for c,l in zip(colors.values(),['GaN','AlGaN','WL','QD'])],loc='upper right',bbox_to_anchor=(1,1.41),ncol=4)
for ax,t in zip([A,B,C,D,E],['A    z方向は3層を含むセルを繰り返す','B    中央断面の圧電分極  Pz','C    圧電電荷の復元と出力の照合','D    古典計算のバンド端とフェルミ準位','E    外側WLから下側GaNへの正孔障壁']):
    ax.set_title(t,loc='left',weight='bold',pad=9,fontsize=11.5)
for ax in (B,C,D):
    layers(ax,.115);ax.grid(axis='y',color='#D6E0E8',lw=.6);ax.axhline(0,color=gray,ls=':',lw=.8)
    ax.set(xlim=(10,21.2) if ax!=D else (-8,40.45),xlabel='z  (nm)')
B.plot(Z,1000*np.array(a['pz']),color=teal,marker='.',lw=1.4,label='中心付近')
B.plot(Z,1000*np.array(a['pz_out']),color=gold,marker='.',lw=1.4,label='外側  x=19.48 nm')
B.set(ylabel='圧電分極  (mC/m²)',ylim=(-10,21));B.legend(loc='upper left')
C.plot(z,a['rho_axis'],color=blue,lw=1.35,label='nextnano 中心軸')
C.scatter(z[1:-1],a['rho_pred'],s=18,facecolors='none',edgecolors=red,lw=.85,label='歪みから復元')
C.set(ylabel='電荷密度 / e  (10¹⁸ cm⁻³)',ylim=(-510,428));C.legend(loc='upper left')
D.plot(Z,a['Ec'],color=blue,label='伝導帯端');D.plot(Z,a['Ev'],color=red,label='価電子帯端')
D.axhline(0,lw=1.3,color=navy,ls='--',label='EF = 0 eV');D.set(ylabel='エネルギー  (eV)',ylim=(-1.7,3.85));D.legend(ncol=3,loc='upper right',fontsize=8.4)
for k,c in zip(d,[gray,teal,red]):
    t,y,u=np.array(d[k]['barriers']).T
    E.plot(100*t,y,'o-',color=c,lw=1.6,ms=5,label='Al '+str(int(k[2:]))+'%')
    E.text(41,y[-1],'%.1f'%y[-1],va='center',color=c,weight='bold')
E.set(xlim=(-1,48),ylim=(0,325),xticks=[0,14.85,24.73,40],xlabel='分極源に対応させた電位の残留係数  (%)',ylabel='推定障壁  (meV)')
E.legend(ncol=3,loc='upper left');E.grid(axis='y',color='#D6E0E8',lw=.6)
fig.text(.04,.024,'BとDは中心に最も近いセル。Cは軸上の格子点。Eの40%以外は歪み固定・静電位を比例換算した感度計算。実測の遮蔽率は未確定。',color=gray,fontsize=9)
fig.savefig(root/'visualize/audit.png',dpi=123);plt.close(fig)
