"""Traceable 2-D checks on sample 1541. No 3-D positions inferred."""
from pathlib import Path
import json,csv,hashlib,itertools
import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib import font_manager as fm
O=Path(__file__).resolve().parent
R=O.parents[2]
pitch=O.parent/'2026-12-12_1541_pitch_check/pitch.json'
thickness=O.parent/'2026-12-13_1541_GaN_thickness/measurement.json'
m,t=[json.loads(p.read_text()) for p in (pitch,thickness)]
src=R/m['source']
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
if sha(src)!=m['sha256']: raise ValueError('TEM input changed')
with src.open(encoding='utf-8-sig') as f:
    csvrows=list(csv.reader(f))
p=t['median_pitch_nm']
al=t['previous_Al_FWHM_nm']
g={'sources':{str(a.relative_to(R)):sha(a) for a in (src,pitch,thickness)},'period_nm':46,
   'pitch_nm':p,'Al_width_nm':[al,t['AlGaN_nm']],'WL_nm':[1,t['WL_nm']],
   'assumptions':'Projection only. Groups and layer assignments retained. Every within-image same-band pair. No filtering or fitting.',
   'points':[],'pairs':[]}
for f in m['fields']:
    for a in f['points']:
        row=csvrows[a['row']-1]
        if row[2]!=f['image'] or list(map(float,row[7:11]))!=[a[k] for k in ('x','y','D','h')]:
            raise ValueError('TEM cross-reference error')
        v=a['h']
        g['points'].append(dict(a,image=f['image'],group=f['group'],periodic_gap=46-a['D'],
            GaN_clearance_total=p-al-v,GaN_clearance_protrusion=p-al-1-v,
            manual_total=p-t['AlGaN_nm']-v,manual_protrusion=t['GaN_nm']-v))
    for a,b in itertools.combinations(f['points'],2):
        if a['band']!=b['band']: continue
        dx=abs(a['x']-b['x'])
        g['pairs'].append(dict(group=f['group'],rows=[a['row'],b['row']],image=f['image'],band=a['band'],
                               dx=dx,projected_gap=dx-.5*(a['D']+b['D'])))
g['points'].sort(key=lambda r:r['row'])
g['pairs'].sort(key=lambda r:r['projected_gap'])
if len(g['points'])!=39 or len(set(a['row'] for a in g['points']))!=39: raise ValueError('row count')
for grp in ('10nm','5nm'):
    pts=[a for a in g['points'] if a['group']==grp]
    pairs=[a for a in g['pairs'] if a['group']==grp]
    print(grp,len(pts),len(pairs),min(a['periodic_gap'] for a in pts),min(a['projected_gap'] for a in pairs))
    for k in ('GaN_clearance_total','GaN_clearance_protrusion','manual_total','manual_protrusion'):
        print(k,round(min(a[k] for a in pts),4),[a['row'] for a in pts if a[k]<=0])
(O/'clearance.json').write_text(json.dumps(g,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
font=Path('/mnt/c/Windows/Fonts/meiryo.ttc')
if font.exists():
    fm.fontManager.addfont(str(font))
    plt.rcParams['font.family']=fm.FontProperties(fname=font).get_name()
plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'axes.unicode_minus':False,'font.size':10})
fig,axs=plt.subplots(2,2,figsize=(13,8.4),layout='constrained')
for group,color,marker in [('10nm','#106b88','o'),('5nm','#ba5827','^')]:
    pts=[a for a in g['points'] if a['group']==group]
    pairs=[a for a in g['pairs'] if a['group']==group]
    for ax,key in zip([axs[0,0],axs[1,0],axs[1,1]],['periodic_gap','GaN_clearance_total','manual_total']):
        ax.scatter([a['row'] for a in pts],[a[key] for a in pts],marker=marker,s=29,label=group+'区分',color=color)
        ax.set_xlabel('TEM原表の行番号')
        if key!='periodic_gap':
            key=key.replace('total','protrusion')
            ax.scatter([a['row'] for a in pts],[a[key] for a in pts],marker=marker,s=29,facecolors='none',edgecolors=color)
    axs[0,1].scatter([a['dx'] for a in pairs],[a['projected_gap'] for a in pairs],marker=marker,s=35,label=group+'区分',color=color)
for ax,title in zip(axs.ravel(),['面内周期46 nmを仮定した周期像との隙間','同一画像・同じ段の全19組の投影隙間','頂上から次のAlGaNまで　WL 1.00 / Al 3.87 nm','頂上から次のAlGaNまで　WL 1.95 / Al 4.67 nm']):
    ax.axhline(0,lw=1,color='#ab283d');ax.set_title(title,loc='left',fontsize=12);ax.set_ylabel('隙間 (nm)');ax.grid(axis='y',alpha=.16)
axs[0,0].legend();axs[0,1].legend();axs[0,1].set_xlabel('投影中心間隔 (nm)')
for ax in axs[1]:
    ax.set_ylim(-3,4.4)
    ax.text(.03,.94,'塗りつぶし＝高さはWL込み　白抜き＝突出高',transform=ax.transAxes,va='top')
fig.suptitle('1541　断面TEM 8画像・39点 ｜ 負値はその仮定での干渉、実物の重なりを示さない',fontsize=14)
fig.savefig(O/'visualize/clearance.png',dpi=150)
