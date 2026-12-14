from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import RegularGridInterpolator

from analyze_ple import CASES, OUT, REPO, PLOT, old

QD = json.loads((OUT/"qd.json").read_text())
PL = json.loads((OUT/"PL_comparison.json").read_text())["data"]["15"]["peak_eV"]
source = REPO/QD["source"]
bias = source/"bias_00000"
q = bias/"Quantum"/"active"
g = CASES["1541_QD_48"]["geometry"]
energies_e = old.table(q/"Gamma"/"energy_spectrum_k00000.dat")[:,1]
energies_v = np.array([state["energy_eV"] for state in QD["all_valence"]])
observed_set = np.max(energies_e)-np.min(energies_v)
p_axes, (potential,) = old.field(bias/"potential.fld")
pot = RegularGridInterpolator(p_axes[::-1],potential,method="linear")
e1 = QD["electron"]["index"]
v1 = QD["selected"]["highest_valence"]["state"]["index"]
axes, volume, _, pe, _ = old.get_state(q/"Gamma",e1,g)
axes_v, _, _, ph, _ = old.get_state(q/"kp6",v1,g)
for ec,vc in zip(axes,axes_v):
    np.testing.assert_array_equal(ec,vc)
x,y,z = axes
coords = np.stack(np.meshgrid(z,y,x,indexing="ij"),axis=-1)
potential_q = pot(coords)
me, mh = (float((volume*potential_q*p).sum()) for p in (pe,ph))
ze, zh = (float((volume*z[:,None,None]*p).sum()) for p in (pe,ph))
mz = (old.weights(y)[None,:,None]*old.weights(x)[None,None,:])
pz_e,pz_h = ((p*mz).sum(axis=(1,2)) for p in (pe,ph))
line = pot(np.column_stack((z,np.zeros(len(z)),np.zeros(len(z)))))
binding = QD["selected"]["highest_valence"]["frozen_density_direct_coulomb_eV"][1]
required = energies_e-PL

summary = {
    "source":QD["source"],
    "TRPL_15K_peak_eV":PL,
    "electron_energies_eV":energies_e.tolist(),
    "calculated_valence_energies_eV":energies_v.tolist(),
    "valence_targets_ignoring_attraction_eV":required.tolist(),
    "searched_valence_span_eV":[float(energies_v.min()),float(energies_v.max())],
    "minimum_required_extension_below_current_valence_window_eV":float(PL-observed_set),
    "highest_calculated_transition_eV":float(observed_set),
    "difference_PL_minus_highest_transition_eV":float(PL-observed_set),
    "reference_pair":{
        "states":[e1,v1],
        "expectation_z_nm":[ze,zh],
        "expectation_phi_V":[me,mh],
        "electrostatic_term_in_gap_eV":float(-(me-mh)),
        "frozen_direct_attraction_eV":binding,
    },
    "plots":{"z_nm":z.tolist(),"probability_per_nm_e":pz_e.tolist(),"probability_per_nm_h":pz_h.tolist(),
             "central_axis_potential_V":line.tolist()},
    "method":"Compare measured photon energy to the range of eigenvalue differences. Infer target valence energies at fixed electron eigenvalues and with zero exciton binding for the plot. Use the existing 3D potential in V, linearly interpolated to wavefunction nodes and normalized trapezoidal volume weights. Both electron and valence-electron Hamiltonians share -e*phi. The difference of their expectations at fixed envelopes diagnoses the electrostatic term, and is not a zero-field eigenvalue simulation or a fit. No smoothing, clipping, filtering, energy offset or new solver calculation."
}
(OUT/"emission_mismatch_diagnostic.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
fig,axs=plt.subplots(1,2,figsize=(11,4.5),layout="constrained")
a,b=axs
blue,red,ink="#265f82","#a34f46","#293c48"
for i,(v,req) in enumerate(zip(energies_e,required),1):
    a.vlines(i,energies_v.min(),energies_v.max(),color=blue,lw=5,label="Computed valence window" if i==1 else None)
    a.plot(i,req,"D",color=red,ms=6,label="Required by measured PL\n(with zero exciton binding)" if i==1 else None)
a.set(xlabel="Computed electron state",ylabel="Valence energy (eV)",title="A  Valence range needed to reach 2.339 eV",xticks=range(1,7))
a.legend(loc="lower right",fontsize=8)
a.grid(axis="y",alpha=.2)
b.plot(z,pz_e,color=blue,label="QD electron ground state")
b.plot(z,pz_h,color=red,label="Highest valence state")
b.axvspan(g["pitch_nm"]+g["AlGaN_nm"],g["pitch_nm"]+g["AlGaN_nm"]+g["WL_nm"],color="#bde3d3",alpha=.6,label="Central WL")
for centre,color in ((ze,blue),(zh,red)):
    b.axvline(centre,color=color,ls=":",lw=1)
b.set(xlabel="Growth coordinate (nm)",ylabel=r"Integrated $|\psi|^2$ (nm$^{-1}$)",title="B  Carrier separation and internal potential")
b.legend(loc="upper center",fontsize=8)
right=b.twinx()
right.plot(z,line,color=ink,ls="--",lw=1.3)
right.set_ylabel("Central-axis electrostatic potential (V)")
fig.suptitle("1541 at 15 K · diagnosis on the saved nextnano output")
fig.savefig(PLOT/"08_emission_mismatch_diagnostic.png",dpi=180)
print(json.dumps({k:v for k,v in summary.items() if k!="plots"},indent=2))

