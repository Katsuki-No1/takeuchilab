from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
rows=json.loads((HERE/"spectra.json").read_text())["data"]
ts=list(map(int,rows))
fig,axs=plt.subplots(1,2,figsize=(10,4.2),layout="constrained")
for i,t in enumerate([15,150,250,300]):
    r=rows[str(t)]
    e=np.array(r["photon_energy_eV"])
    I=np.array(r["integrated_counts_per_original_bin"])
    line,=axs[0].plot(e,I,label=f"{t} K")
    idx=r["maximum_index0"]
    axs[0].plot(e[idx],I[idx],"o",color=line.get_color(),ms=4)
axs[0].set(xlabel="Photon energy (eV)",ylabel="Post-peak counts per original bin",
           yscale="symlog",title="A  Existing time-integrated TRPL",xlim=(2.09,2.525))
axs[0].legend()
axs[1].plot(ts,[rows[str(t)]["maximum_energy_eV"] for t in ts],marker="o",color="#345c73")
axs[1].set(xlabel="Temperature (K)",ylabel="Highest-bin energy (eV)",title="B  Maximum over all saved bins")
for a in axs:
    a.grid(alpha=.25)
fig.suptitle("1541 PL reference · pulsed measurement")
folder=HERE/"visualize"
folder.mkdir(exist_ok=True)
fig.savefig(folder/"reference_TRPL.png",dpi=170)

