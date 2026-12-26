"""Inspect the monitoring CSV only. Never launches a solver."""
from pathlib import Path
import hashlib
import json

import numpy as np
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib import font_manager

out = Path(__file__).resolve().parent
source = out / "Al10.memory.csv"
data = np.genfromtxt(source, names=True, delimiter=",", dtype=np.int64)
t = data["elapsed_ms"]/1000.
assert np.all(np.diff(t)>0)
dt = np.diff(t, prepend=t[0])
gap = dt > 10.
shown = np.cumsum(np.where(gap,0.,dt))
ws, pk, pv, avail, commit = (data[name]/2**30 for name in (
    "ws_bytes","peak_ws_bytes","private_bytes","available_bytes","commit_left_bytes"))
low = avail < 350/1024
gaps = np.flatnonzero(gap)
start = np.flatnonzero(low & (gap | ~np.r_[False,low[:-1]]))
end = np.flatnonzero(low & (np.r_[gap[1:], False] | ~np.r_[low[1:],False]))
assert len(start) == len(end)

def at(x, index):
    return dict(row_zero_based=int(index), elapsed_s=t[index], shown_s=shown[index], GiB=x[index])

result = dict(csv=source.name, sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
    rows=len(data), elapsed_at_last_row_s=t[-1], summed_intervals_le_10s=shown[-1],
    cumulative_cpu_s=data["cpu_ms"][-1]/1000.,
    gaps_over_10s=[dict(before_s=t[i-1],after_s=t[i], gap_s=dt[i],
                        cpu_change_s=(data["cpu_ms"][i]-data["cpu_ms"][i-1])/1000.) for i in gaps],
    start_available_GiB=avail[0], os_total_GiB=data["physical_total_bytes"][0]/2**30,
    peak_working_set=at(pk,pk.argmax()), sampled_peak_private=at(pv,pv.argmax()),
    min_available=at(avail,avail.argmin()), min_commit_headroom=at(commit,commit.argmin()),
    below_350_MiB=[dict(start_s=t[a],end_s=t[b],span_s=t[b]-t[a]) for a,b in zip(start,end)])
(out/"memory.json").write_text(json.dumps(result,indent=2)+"\n")
for f in ("meiryo.ttc","meiryob.ttc"):
    font_manager.fontManager.addfont("/mnt/c/Windows/Fonts/"+f)
ink="#16344b"
mpl.rcParams.update({"font.family":"Meiryo","font.size":10,"text.color":ink,
    "axes.labelcolor":ink,"xtick.color":ink,"ytick.color":ink,"axes.spines.top":False,
    "axes.spines.right":False,"axes.spines.left":False,"axes.spines.bottom":False})
fig, axes=plt.subplots(2,1,figsize=(11,6.4),sharex=True)
fig.subplots_adjust(top=.81,left=.09,right=.96,hspace=.35,bottom=.18)
fig.text(.06,.925,"1541    |    暗状態の3次元計算とメモリ使用量",fontsize=17,weight="bold")
fig.text(.06,.86,f"300 K   /   Al 10%   /   電子8・正孔16準位      常駐ピーク {pk.max():.2f} GiB      空き最小 {avail.min()*1024:.0f} MiB      コミット余裕最小 {commit.min():.2f} GiB",fontsize=11)
for ax in axes:
    ax.set_ylabel("GiB")
    ax.grid(axis="y",color="#DCE5ED")
    ax.set_axisbelow(True)
    ax.set_xlim(0,max(shown[-1]/60, .1))
    ax.tick_params(length=0)
    for i in gaps:
        ax.axvline(shown[i]/60, color="#909DA5", linestyle=":",lw=1)
for ax,y,label,col in [(axes[0],ws,"nextnano 常駐量","#1561A0"),
                       (axes[0],pv,"プライベートバイト","#937445"),
                       (axes[1],avail,"Windows 空き物理メモリ","#007E75")]:
    for j,group in enumerate(np.split(np.arange(len(t)), gaps)):
        ax.plot(shown[group]/60,y[group],lw=1.2,c=col,label=label if j==0 else None)
axes[1].axhline(350/1024,color="#BC4B2A",ls="--",lw=1.1,label="350 MiB（12秒継続で停止）")
axes[1].scatter(shown[low]/60,avail[low],s=10,c="#BC4B2A",zorder=4)
for ax,peak in zip(axes,[max(pk.max(),pv.max()),avail.max()]):
    ax.set_ylim(0,peak*1.25)
    ax.legend(loc="upper right",frameon=False,ncol=2,fontsize=9)
axes[1].set_xlabel("監視間隔が10秒以内の区間をつないだ時間（分）",labelpad=8)
fig.text(.06,.046,f"約2秒ごとに記録。縦点線は欠測 {len(gaps)} 区間（計 {dt[gap].sum()/3600:.2f} 時間）。未観測区間を補間せず、平滑化・規格化なし。",fontsize=9)
(out/"visualize").mkdir(exist_ok=True)
fig.savefig(out/"visualize/memory.png",dpi=135)
plt.close(fig)
print(len(data),shown[-1],pk.max(),pv.max(),avail.min(),commit.min())
