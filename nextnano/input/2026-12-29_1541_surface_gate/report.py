"""Figures for the extended lightweight series only. Does not start nextnano."""
from evaluate import inspect,compare,gate,write,geometry,LIMIT,top,wl,height,pitch,barrier,O
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt, font_manager as fm
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
for f in ['/mnt/c/Windows/Fonts/meiryo.ttc','C:/Windows/Fonts/meiryo.ttc']:
    if Path(f).exists():
        fm.fontManager.addfont(f)
        plt.rcParams['font.family']=fm.FontProperties(fname=f).get_name()
        break
plt.rcParams.update({'font.size':10,'axes.spines.right':False,'axes.spines.top':False,'axes.unicode_minus':False,
                     'axes.titlesize':12,'axes.titlepad':11,'legend.fontsize':9})
v=O/'visualize'
v.mkdir(exist_ok=True)
cl=['cFree','cSheet','cStrong','cPin','cHigh','cCap']
ql=['pin12','exact12','mix12','mix24','mix16','mix32','mix50','sheet32','trap32','trap40','trap50']
r={n:inspect(n) for n in cl+ql}
for model in ['trap','pin']:
    res=gate(model,'pilot')
    write(O/('gate_'+model+'_pilot.json'),res)
for n in ql:
    a=r[n]
    print(n,round(a['seconds'],2),round(a['observed_peak_MiB'],2),a['iterations'][-1],a['e']['tail'],a['fails'])
summary=dict(geometry=geometry(),criteria=LIMIT,results=r,
    comparisons=[compare(pair,r) for pair in [('trap32','trap50'),('trap40','trap50'),('mix32','mix50')]],
    plotted_data='All native iteration rows, complete occupations, raw axial traces from 2*pitch to material boundary excluding metal. No fit or filter.')
write(O/'diagnostics.json',summary)
blue='#175b9b'
green='#007c70'
orange='#d06a19'
red='#b03250'
gray='#616d80'
purple='#7342a0'
cols=[gray,orange,green,blue,purple,red]
labels=['表面準位なし','表面準位 1×10¹²','表面準位 5×10¹²','電位固定 1.0 eV','電位固定 1.4 eV','GaN追加 3 nm・固定 1.0 eV']
fig,ax=plt.subplots(2,2,figsize=(13,8.6),layout='constrained')
mesh=r['trap50']['structure']['mesh_slice']
a=ax[0,0]
colors={'GaN':'#dae5ec','Barrier_Al10':'#6888b7','QD_In40':'#de6a3b','WL_In10':'#f4c96b'}
vals=[k for k in mesh['labels'] if mesh['labels'][k] in colors]
z=np.array(mesh['z_nm'])
low=np.argmin(abs(z))
M=np.array(mesh['cells'])[low:]
M=np.vectorize(vals.index)(M)
a.pcolormesh(mesh['x_nm'],z[low:],M,cmap=ListedColormap([colors[mesh['labels'][k]] for k in vals]),
             vmin=-.5,vmax=len(vals)-.5,edgecolor='#ffffff60',linewidth=.24)
a.legend(handles=[Patch(color=c,label=n) for n,c in zip(['GaN','AlGaN','QD','WL'],colors.values())],
         ncol=4,loc='upper center',bbox_to_anchor=(.5,-.16),frameon=False)
a.set(xlabel='x (nm)',ylabel='z (nm)')
a.set_title('A    実際の格子断面　y = 2.875 nm、下地を除く',loc='left')
a=ax[0,1]
for n,c,l in zip(cl,cols,labels):
    trace=np.array(r[n]['axis_z_Ec_nm_eV'])
    a.plot(*trace.T,lw=1.6,color=c,label=l,ls='--' if n=='cCap' else '-')
a.axvspan(3*pitch,top,color='#6384b0',alpha=.1)
a.axhline(0,color='#526879',lw=.7)
a.set(xlabel='z (nm)',ylabel='伝導帯端 (eV)')
a.legend(ncol=2,loc='lower right',framealpha=.9,fontsize=8)
a.set_title('B    古典Poisson　中心軸の表面条件による差',loc='left')
a=ax[1,0]
for n,c,l in zip(cl,cols,labels):
    trace=np.array(r[n]['axis_z_density_nm_1e18_cm3'])
    a.semilogy(trace[:,0],trace[:,1]*1e18,'.',lw=1.35,ms=3.5,color=c,ls='--' if n=='cCap' else '-')
a.axvspan(3*pitch,top,color='#6384b0',alpha=.1)
a.set(xlabel='z (nm)',ylabel='自由電子密度 (cm⁻³)')
a.set_title('C    古典Poisson　同じ軸上の電子密度（色はBと共通）',loc='left')
a=ax[1,1]
for n,c,l in [('trap50',green,'表面準位 5×10¹² cm⁻²'),('mix50',blue,'電位固定 1.0 eV')]:
    t=np.array(r[n]['axis_z_Ec_nm_eV'])
    a.plot(*t.T,color=c,label=l,linewidth=1.8)
    for k in ('inside_Al','near_outer_Al'):
        x,y=r[n]['Ec_points'][k]
        a.scatter(x,y,color=c,s=26)
        a.annotate(f'{y:.3f}',(x,y),xytext=(-12,7),textcoords='offset points',color=c,fontsize=9)
a.axvspan(3*pitch,top,color='#6384b0',alpha=.1)
a.axhline(0,color='#526879',lw=.7)
a.set(xlabel='z (nm)',ylabel='伝導帯端 (eV)')
a.margins(y=.13)
a.set_title('D    自己無撞着計算　電子50・正孔100準位',loc='left')
a.legend(loc='upper left',frameon=False)
for a in ax.ravel()[1:]:
    a.grid(axis='y',alpha=.15)
    a.set_xlim(2*pitch,39.5 if a!=ax[1,1] else top+.5)
fig.suptitle('1541　最上段から表面への変化 ｜ 薄青は最上層AlGaN、表面準位密度は仮定値（cm⁻²）',fontsize=15)
fig.savefig(v/'bands.png',dpi=150)
plt.close(fig)
fig,axs=plt.subplots(2,2,figsize=(13.3,8.1),layout='constrained')
a,b,c,d=axs.ravel()
for n,color,l in [('pin12',gray,'固定 12/24・混合1'),('exact12',purple,'固定 12/24・毎回厳密'),('mix12',red,'固定 12/24・混合0.5'),('mix50',blue,'固定 50/100'),('trap50',green,'表面 50/100')]:
    arr=np.array(r[n]['iterations'])
    a.semilogy(arr[:,0],arr[:,2],color=color,label=l,lw=1.5)
    keep=np.diff(arr[:,1],prepend=0)==1
    a.scatter(arr[keep,0],arr[keep,2],s=10,color=color)
a.axhline(LIMIT['residual'],c='#965a51',ls='--',lw=1)
a.set(xlabel='反復番号　点＝固有状態の再計算',ylabel='電子密度の残差 (1)')
a.legend(ncol=1,loc='lower right',fontsize=8)
a.set_title('A    正常終了でも残差の大きな条件がある',loc='left')
for n,color,l in [('trap32',orange,'表面 32/64'),('trap40',purple,'表面 40/80'),('trap50',green,'表面 50/100'),('mix50',blue,'固定 50/100')]:
    occ=r[n]['e']['occupations']
    b.semilogy(range(1,len(occ)+1),occ,color=color,ls='--' if n=='trap50' else '-',lw=1.35,label=l)
    b.scatter(len(occ),occ[-1],color=color,s=42,zorder=4)
b.axhline(LIMIT['tail_carriers'],c='#965a51',ls='--',lw=1)
b.set(xlabel='電子準位の番号　点＝最終準位',ylabel='占有数 (電子 / セル)')
b.set_title('B    表面準位ありでは電子32準位で打ち切ると基準超過',loc='left')
b.legend(loc='lower left',fontsize=8)
for axis,key,ylabel,title in [(c,'seconds','計算時間 (秒)','C    2スレッドでの所要時間'),(d,'observed_peak_MiB','観測ピーク (MiB)','D    ソルバーの常駐メモリ')]:
    for names,col,off,label in [(['mix24','mix32',None,'mix50'],blue,-.18,'固定'),([None,'trap32','trap40','trap50'],green,.18,'表面')]:
        for i,n in enumerate(names):
            if n is None:continue
            val=r[n][key]
            axis.bar(i+off,val,.34,color=col,label=label if i==(0 if col==blue else 1) else None)
            axis.text(i+off,val+1.8,f'{val:.1f}',ha='center',fontsize=9,color=col)
    axis.set_xticks(range(4),['24/48','32/64','40/80','50/100'])
    axis.set(xlabel='電子 / 正孔の要求準位数',ylabel=ylabel)
    axis.margins(y=.24)
    axis.legend(ncol=2,loc='upper left',frameon=False)
    axis.set_title(title,loc='left')
for x in axs.ravel():
    x.grid(axis='y',alpha=.15)
    x.set_axisbelow(True)
fig.suptitle('1541　数値収束の確認 ｜ 表面＝占有で変化するアクセプター、固定＝有効障壁1.0 eV、破線基準は10⁻³',fontsize=14)
fig.savefig(v/'gate.png',dpi=150)
