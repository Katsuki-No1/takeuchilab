from __future__ import annotations

import json
from pathlib import Path
import sys

from analyze_native import HERE, SPEC, REFERENCE, previous

sys.path.insert(0,str(HERE.parent/"2026-12-05_InGaN_PLE_optical_edges"))
from compare_ple import frozen_coulomb


def run_case(name):
    r=json.loads((HERE/f"{name}_native.json").read_text())
    case=SPEC["native_deep"] if name=="1541_deep320" else SPEC["cases"][name]
    mats=case["materials"]
    g=case["geometry"]
    # Average the dielectric tensor into the same constant used in the parent 3D estimate.
    material=mats["WL_In20"]
    eps=(material["epsilon_parallel"]*material["epsilon_perpendicular"]**2)**(1/3)
    q=HERE/name/"bias_00000"/"Quantum"/"active"
    selections={"ground_pair":r["baseline_pair"],
                "strongest_TE_near_5meV":r["near_TRPL"]["5meV"]["brightest_inplane"],
                "strongest_TE_e1_near_25meV":r["near_TRPL"]["25meV"]["brightest_inplane_e1"],
                "strongest_TE_near_25meV":r["near_TRPL"]["25meV"]["brightest_inplane"]}
    out={}
    for label,pair in selections.items():
        if pair is None:
            continue
        i,j=pair["e"],pair["h"]
        axes,_,_,pe,e=previous.get_state(q/"Gamma",i,g)
        _,_,_,ph,h=previous.get_state(q/"kp6",j,g)
        correction=[frozen_coulomb(axes,pe,ph,eps,step) for step in (.30,.22)]
        out[label] = {"pair":pair,"e_QD_fraction":e["weight_QD"],
                      "h_QD_fraction":h["weight_QD"],"h_WL_fraction":h["weight_WL"],
                      "frozen_direct_coulomb_eV":correction,
                      "estimated_photon_eV":pair["E_eV"]-correction[-1]}
    return out


if __name__=="__main__":
    reference={"PL_eV":REFERENCE,"method":
        "Frozen-density screened direct Coulomb integral with uniform effective static permittivity. Values are evaluated on 0.30 and 0.22 nm resampling grids. This is a magnitude check with prescribed single-particle densities. It does not solve a correlated exciton or carrier population.",
        "cases":{name:run_case(name) for name in sys.argv[1:]}}
    print(json.dumps(reference,indent=2))
    (HERE/"selected_coulomb_estimates.json").write_text(json.dumps(reference,indent=2,allow_nan=False)+"\n")

