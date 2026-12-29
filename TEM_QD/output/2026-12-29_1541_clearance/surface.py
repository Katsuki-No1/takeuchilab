"""Compare aligned display maps. Positions only. No composition estimate."""
import json,hashlib,sys
from pathlib import Path
from PIL import Image
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt, font_manager as fm
O=Path(__file__).resolve().parent
sys.path.insert(0,str(O.parent/'2026-12-03_AlGaN_EDS_width'))
from measure_al_bands import scale_bar,crossing,COLUMN_WINDOWS,SETTINGS,widths
D=Path('/mnt/c/Users/clann/Documents/takeuchi_lab/学会/学会data/InGaNQD(2025)/InGaN QD TEM/1541/eds')
images={}
r={'sources':{},'groups':{},'ranges':{'exterior':[0,25],'interior':[65,90],
  'edge_search':[25,65],'In_peak':[115,170],'Al_peak':[32,90],'Al_valleys':[[0,25],[98,145]]},
  'method':'Raw channel row mean. Ga and HAADF at 50% of plateau step. Al top band at half prominence (2026-12-03). No filtering or registration.'}
for name,suffix,ch in [('HAADF','HAADF',0),('Ga','Ga-wt',0),('Al','Al-wt',2),('In','In-wt',0)]:
    p=D/('SI 1000 kx HAADF-BF-'+suffix+'.jpg')
    rgb=np.array(Image.open(p).convert('RGB'))
    if rgb.shape!=(512,782,3): raise ValueError('shape')
    cal=scale_bar(rgb)
    if cal['bar_pixels']!=116: raise ValueError('scale')
    images[name]=rgb
    r['sources'][name]=dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),channel=ch,scale=cal)
nm=10/116
for key,(x0,x1) in COLUMN_WINDOWS.items():
    traces={k:im[:,x0:x1,r['sources'][k]['channel']].mean(axis=1) for k,im in images.items()}
    g={'columns':[x0,x1],'profile':{k:a[:180].tolist() for k,a in traces.items()},'edges':{}}
    for k in ('HAADF','Ga'):
        a=traces[k]
        outer=a[:25].mean()
        inner=a[65:90].mean()
        threshold=(outer+inner)/2
        pos=np.flatnonzero((a[25:65]<threshold)&(a[26:66]>=threshold))+25
        if len(pos)!=1: raise ValueError('ambiguous edge')
        y=crossing(a,int(pos[0]),int(pos[0]+1),threshold)
        g['edges'][k]=dict(outside=outer,inside=inner,threshold=threshold,y=y)
    a=traces['Al']
    band=widths(a,SETTINGS[0],nm)[0]
    peak=band['peak_row_px']
    j=int(np.flatnonzero(a[:peak]<band['half_height_level'])[-1])
    al=crossing(a,j,j+1,band['half_height_level'])
    ip=int(np.argmax(traces['In'][115:170])+115)
    g['edges']['Al']=dict(y=al,band=band)
    g['edges']['In']=dict(y=ip)
    g['differences_nm']={k:dict(Al_minus_edge=(al-g['edges'][k]['y'])*nm,
                                 In_peak_minus_edge=(ip-g['edges'][k]['y'])*nm) for k in ('Ga','HAADF')}
    print(key,'px', {k:round(v['y'],3) for k,v in g['edges'].items()},g['differences_nm'])
    r['groups'][key]=g
(O/'surface.json').write_text(json.dumps(r,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
font='/mnt/c/Windows/Fonts/meiryo.ttc'
fm.fontManager.addfont(font)
plt.rcParams.update({'font.family':fm.FontProperties(fname=font).get_name(),'font.size':10,'axes.unicode_minus':False})
fig,axs=plt.subplots(4,2,figsize=(12,8),layout='constrained',gridspec_kw={'width_ratios':[.9,1.4]})
g=r['groups']['full']
for (left,ax),k in zip(axs,images):
    e=g['edges'][k]
    left.imshow(images[k][:180],interpolation='nearest',aspect='auto')
    left.set_ylabel(k+'   y (px)')
    left.set_xticks([130,390,650])
    for x in (130,390,650):left.axvline(x,c='#f1ee99',lw=.75,ls='--')
    left.axhline(e['y'],lw=.9,color='#65dcd0')
    for s,c in [('left','#e3ad5c'),('right','#a1c3bf'),('full','#073f59')]:
        ax.plot(r['groups'][s]['profile'][k],color=c,lw=1.3,label=s)
    for n,(a,b) in enumerate(([[0,25],[65,90],[25,65]] if k in ('Ga','HAADF') else [[0,25],[98,145],[32,90]] if k=='Al' else [[115,170]])):
        ax.axvspan(a,b,color='#dfe9e6' if n<2 and k!='In' else '#f9efd4',zorder=-2)
    if k!='In':
        ax.axhline(e['threshold'] if k!='Al' else e['band']['half_height_level'],color='#798792',ls='--',lw=.8)
    ax.axvline(e['y'],lw=1.4,c='#b53648')
    ax.text(.99,.89,f"{k}   y = {e['y']:.1f} px",ha='right',transform=ax.transAxes,color='#932336',va='top',bbox=dict(fc='white',ec='none',alpha=.85))
    ax.set(xlim=(0,179),ylabel='表示値の列平均')
axs[-1,1].legend(ncol=3,loc='upper left',fontsize=9)
axs[-1,0].set_xlabel('画像の列 x (px)')
axs[-1,1].set_xlabel('画像の上からの距離 y (px)　赤線＝位置　緑灰＝参照窓　薄黄＝探索窓')
fig.suptitle('1541　上端と最上段の照合 ｜ 10 nm / 116 px、中央520列と左右各260列',fontsize=15)
fig.savefig(O/'visualize/surface.png',dpi=150)
