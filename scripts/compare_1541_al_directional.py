"""Extract directional WL barriers and evaluate a conditional kinetic network."""

import argparse
import hashlib
import json
from pathlib import Path
from runpy import run_path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import eigh_tridiagonal

from tlab_analysis import escape_rates as rates

ROOT = Path(__file__).resolve().parents[1]
NEXT = ROOT / "nextnano"
CARRIERS = ("electron", "hole")
COLORS = ("#667380", "#256589", "#b2512a")
HBAR2_2M0 = 0.0380998212
TEMPERATURE = np.arange(25., 301., 1.)
RHO = 1e4           # Common GaN thermal prefactor / total QD capture.
LOW_HIGH = (1e2, 1e5)
STATES = ("H", "L", "W", "M+", "M-")
REMOVAL = {"H": .25, "L": .25, "W": .1, "M+": 1., "M-": 1.}
COMMON = {"W:H": .5, "W:L": .5, "H:W": .05, "L:W": .02,
          "M+:W": .2, "M-:W": .2}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def confined_reference(z, potential, mass, layer):
    """Dirichlet finite-volume one-dimensional level and regional weights."""
    dz = np.diff(z)
    faces = np.r_[z[0]-dz[0]/2, (z[1:]+z[:-1])/2, z[-1]+dz[-1]/2]
    widths = np.diff(faces)
    coupling = HBAR2_2M0 / (dz*(mass[:-1]+mass[1:])/2)
    diagonal = potential.copy()
    diagonal[:-1] += coupling/widths[:-1]
    diagonal[1:] += coupling/widths[1:]
    diagonal[0] += 2*HBAR2_2M0/(mass[0]*widths[0]**2)
    diagonal[-1] += 2*HBAR2_2M0/(mass[-1]*widths[-1]**2)
    levels, wave = eigh_tridiagonal(diagonal, -coupling/np.sqrt(widths[:-1]*widths[1:]))
    weight = np.sum(wave[layer]**2, axis=0)
    return levels, weight, wave**2/widths[:, None]


def electron_reference(xyz, materials, ec, geometry, material_values):
    x, y, z = xyz
    j = np.argmin(abs(y))
    bottom = geometry["pitch_nm"]+geometry["AlGaN_nm"]
    top = bottom+geometry["WL_nm"]
    errors, choices = [], []
    for lateral in (13., 15.5):
        i = np.argmin(abs(x-lateral))
        for margin in (2.5, 3.5):
            use = (z >= bottom-margin)&(z <= top+margin)
            line_name = materials[use,j,i]
            if np.any(np.char.startswith(line_name, "QD_")):
                raise ValueError("off-axis reference entered a QD")
            mass = np.array([material_values[name]["me_parallel"] for name in line_name])
            subset = z[use]
            potential = ec[use,j,i]
            levels, weight, probability = confined_reference(
                subset, potential, mass, line_name == "WL_In15")
            lower_shoulder = float(potential[subset < bottom].max())
            # A high-energy Dirichlet box mode can have a majority of its
            # weight in WL. Require a level below the local lower shoulder.
            matches = np.flatnonzero((weight >= .5) & (levels < lower_shoulder))
            row = {"x_y_nm": [float(x[i]), float(y[j])], "margin_nm":margin,
                   "z_nm":subset.tolist(),"Ec_eV":potential.tolist(),
                   "mass_m0":mass.tolist(),"wl_weights":weight.tolist(),
                   "levels_eV":levels.tolist(), "lower_shoulder_Ec_eV":lower_shoulder}
            if not len(matches):
                errors.append(row)
                continue
            idx = int(matches[0])
            peak = int(np.argmax(probability[:,idx]*(line_name=="WL_In15")))
            row.update(selected_index=idx+1,energy_eV=float(levels[idx]),
                       probability_per_nm=probability[:,idx].tolist(),
                       peak_xyz_nm=[float(x[i]),float(y[j]),float(subset[peak])],
                       weight_WL=float(weight[idx]))
            choices.append(row)
    if not choices:
        raise ValueError("no majority-WL electron level in any tested finite cut")
    return {"selected":choices[-1], "tests":choices, "no_majority_state":errors}


def barriers(reader, xyz, names, potential, actual, geometry, max_radius_nm=np.inf):
    x, y, z = xyz
    p = geometry["pitch_nm"]
    bottom = p+geometry["AlGaN_nm"]
    top = bottom+geometry["WL_nm"]
    depth = z[:,None,None]
    r2 = x[None,None,:]**2+y[None,:,None]**2
    outside = r2 >= (geometry["D_nm"]/2+1.)**2
    gan = names=="GaN"
    not_dot = names!="QD_In18p85"
    wl = (depth>=bottom)&(depth<top)&(names=="WL_In15")
    seed = reader["choose_seed"](xyz, wl, actual["peak_xyz_nm"])
    routes = {}
    for key, limits, endpoints in (
        ("plus",(bottom,top+1.5),(top+.35,top+1.5)),
        ("minus",(p-1.5,top),(p-1.5,p-.35)),
    ):
        lo,hi=limits
        el,eh=endpoints
        permit=not_dot&(depth>=lo)&(depth<=hi)&(r2<=max_radius_nm**2)
        target=gan&outside&(depth>=el)&(depth<=eh)&permit
        saddle, path = reader["minimax_path"](potential,permit,target,seed)
        k,j,i=path.T
        points=np.column_stack((x[i],y[j],z[k]))
        along=potential[k,j,i]
        reference=actual["carrier_energy_eV"]
        maximum=int(np.argmax(along))
        assert np.isclose(along[maximum],saddle)
        routes[key]={"barrier_eV":max(0.,saddle-reference),"signed_barrier_eV":saddle-reference,
                     "saddle_xyz_nm":points[maximum].tolist(),
                     "saddle_material":str(names[k[maximum],j[maximum],i[maximum]]),
                     "path_xyz_nm":points.tolist(),"path_relative_eV":(along-reference).tolist(),
                     "path_materials":names[k,j,i].tolist(),
                     "endpoint_window_nm":list(endpoints),"permitted_z_nm":list(limits),
                     "target_cells":int(target.sum()),"permitted_cells":int(permit.sum())}
    return routes


def analyze(case, task, cfg, reader, verify):
    path=task/case
    assert (path/"job_done.txt").is_file() and (path/"copy_complete.txt").is_file()
    assert digest(path/f"{case}.nnp")==cfg["sha256"]
    assert (task/f"{case}.log").read_text(encoding="utf-8-sig").startswith("Exit code: 0")
    materials={m:verify(path,m,expected,cfg["temperature_K"]) for m,expected in cfg["materials"].items()}
    xyz,names,ec,ev=reader["device"](path)
    g=cfg["geometry"]
    q=path/"bias_00000/Quantum/active"
    state_lists={}
    for carrier,band in zip(CARRIERS,("Gamma","kp6")):
        state_lists[carrier]=reader["candidate_spectrum"](q/band,g)
    h=next(row for row in state_lists["hole"] if row["weight_WL"]>=.5)
    e=electron_reference(xyz,names,ec,g,cfg["materials"])
    e_qd=min((s for s in state_lists["electron"] if s["weight_QD"]>=.5),
             key=lambda s:s["energy_eV"],default=None)
    origins = {"electron":{**e["selected"],"carrier_energy_eV":e["selected"]["energy_eV"]},
               "hole":{**h,"carrier_energy_eV":-h["energy_eV"]}}
    data={}
    for carrier,u in zip(CARRIERS,(ec,-ev)):
        origin=origins[carrier]
        route=barriers(reader,xyz,names,u,origin,g)
        limited = barriers(reader, xyz, names, u, origin, g, max_radius_nm=16.)
        data[carrier] = {"origin":origin,"routes":route,"radius_16nm_routes":limited}
    data["electron"]["cut_reference"]=e
    data["electron"]["QD_candidate"]=e_qd
    data["electron"]["WL_minus_QD_eV"]=(
        e["selected"]["energy_eV"]-e_qd["energy_eV"] if e_qd is not None else None)
    data["hole"]["majority_QD_candidates"]=[
        row for row in state_lists["hole"] if row["weight_QD"]>=.5]
    section_y=int(np.argmin(abs(xyz[1])))
    return {"al_fraction":cfg["al_fraction"],"temperature_K":cfg["temperature_K"],
            "geometry":g,"material_database_check":materials,"carrier":data,
            "states":state_lists,"input_sha256":cfg["sha256"]}, {
        "x_nm":xyz[0],"z_nm":xyz[2],"xz_Ec_eV":ec[:,section_y,:],
        "xz_minus_Ev_eV":-ev[:,section_y,:],"xz_material":names[:,section_y,:]}


def compare(model_cases):
    data={}
    for case in model_cases.values():
        al=int(round(100*case["al_fraction"]))
        data[al]={}
        for carrier in CARRIERS:
            barriers_=[case["carrier"][carrier]["routes"][d]["barrier_eV"] for d in ("plus","minus")]
            boltz=np.exp(-np.array(barriers_)[:,None]/(rates.KB_EV_K*TEMPERATURE[None,:]))
            up,down=RHO*boltz
            denominator=1+REMOVAL["W"]+up+down
            first=np.stack((up,down,np.ones(len(up)),np.full(len(up),REMOVAL["W"])))/denominator
            # Pulse cohort starts with one carrier in W. Time unit = 1/(c_H+c_L).
            terminal, totals, at_300 = [], [], None
            for i,(a,b) in enumerate(zip(up,down)):
                k,trans,loss=rates.population_matrix(
                    STATES,REMOVAL,{**COMMON,"W:M+":a,"W:M-":b})
                initial=np.array([0.,0.,1.,0.,0.])
                integrated=rates.LinearResponse(k).steady(initial)
                endpoint=integrated*loss
                np.testing.assert_allclose(endpoint.sum(),1.,atol=1e-9)
                terminal.append(endpoint)
                totals.append(integrated[2])
                if TEMPERATURE[i]==300:
                    ts=np.linspace(0,12,241)
                    pulse=rates.LinearResponse(k).pulse(initial)
                    population=pulse(ts)
                    flow=population[:,None,:]*trans
                    at_300={"time_times_c":ts,"population":population,
                            "net_up":flow[:,3,2]-flow[:,2,3],
                            "net_down":flow[:,4,2]-flow[:,2,4],
                            "capture":flow[:,0,2]+flow[:,1,2]}
            data[al][carrier]={"factor":boltz,"first":first,"terminal":np.asarray(terminal).T,
                               "integrated_W":np.asarray(totals),"at_300":at_300,
                               "capture_sensitivity":np.array([
                                   1/(1+REMOVAL["W"]+rho*boltz.sum(axis=0)) for rho in LOW_HIGH])}
    for al_,rows in data.items():
        for carrier,row in rows.items():
            up0=data[0][carrier]["factor"][0]
            down=row["factor"][1]
            row["only_lower_changed"]=1/(1+REMOVAL["W"]+RHO*(up0+down))
    return data


def figures(path, cases, comp):
    path.mkdir(exist_ok=True)
    direction_text={"plus":"+c  upper GaN","minus":"−c  lower GaN"}
    fig,axs=plt.subplots(2,2,figsize=(11,7.2),layout="constrained")
    for i,carrier in enumerate(CARRIERS):
        for j,direction in enumerate(("plus","minus")):
            ax=axs[i,j]
            for (name,case),color in zip(cases.items(),COLORS):
                route=case["carrier"][carrier]["routes"][direction]
                al=int(round(100*case["al_fraction"]))
                points=np.asarray(route["path_xyz_nm"])
                s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(points,axis=0),axis=1))]
                u=np.asarray(route["path_relative_eV"])
                label=f"{al}% Al  ·  {route['barrier_eV']*1000:.0f} meV"
                ax.plot(s,u,".-",color=color,label=label,ms=3)
                im=u.argmax()
                ax.plot(s[im],u[im],"^",color=color)
            ax.axhline(0,color="#8a8f95",ls="--",lw=1)
            ax.set(title=f"{carrier.capitalize()}  ·  {direction_text[direction]}",
                   xlabel="Distance along path (nm)",ylabel="Potential − WL reference (eV)")
            ax.legend(fontsize=8)
    fig.suptitle("1541 · 3D nextnano paths at 25 K · fixed shape and In composition")
    fig.savefig(path/"01_directional_barriers.png",dpi=165)
    plt.close(fig)

    fig,axs=plt.subplots(2,3,figsize=(13,7.4),layout="constrained")
    for i,carrier in enumerate(CARRIERS):
        a,b,c=axs[i]
        for al,color in zip(comp,COLORS):
            entry=comp[al][carrier]
            a.semilogy(TEMPERATURE,entry["factor"][0],color=color,label=f"{al}% Al")
            a.semilogy(TEMPERATURE,entry["factor"][1],color=color,ls="--")
            b.plot(TEMPERATURE,100*entry["first"][2],color=color,label=f"{al}% Al")
            b.plot(TEMPERATURE,100*entry["only_lower_changed"],color=color,ls=":")
            c.fill_between(TEMPERATURE,100*entry["capture_sensitivity"][1],
                           100*entry["capture_sensitivity"][0],color=color,alpha=.11)
            c.plot(TEMPERATURE,100*entry["first"][2],color=color,label=f"{al}% Al")
        a.set(title=f"{carrier.capitalize()} · upper (+c) solid, lower (−c) dashed",
              ylabel="Thermal factor exp(−ΔE/kT)",ylim=(1e-15,1),xlabel="Lattice temperature (K)")
        b.set(title="First capture · dotted: only lower branch changed",
              xlabel="Lattice temperature (K)",ylabel="QD capture before first exit (%)",ylim=(-2,101))
        c.set(title="Capture sensitivity to assumed prefactor",
              xlabel="Lattice temperature (K)",ylabel="QD capture before first exit (%)",ylim=(-2,101))
        a.legend(fontsize=8)
    fig.suptitle("Conditional thermal model · 25 K barriers held fixed · one initial WL carrier")
    fig.savefig(path/"02_rates_and_capture.png",dpi=165)
    plt.close(fig)

    fig,axs=plt.subplots(2,2,figsize=(10.6,7.3),layout="constrained")
    for i,carrier in enumerate(CARRIERS):
        for j,quantity in enumerate(("first","terminal")):
            ax=axs[i,j]
            accumulated=np.zeros(3)
            for n,(label,color) in enumerate(zip(("Upper GaN","Lower GaN","QD","WL loss"),
                                                  ("#5979ae","#ca683d","#36745d","#a5abb5"))):
                heights=[]
                for item in comp.values():
                    r=item[carrier][quantity][:,-1]
                    heights.append(100*(r[n] if j==0 else (r[3],r[4],r[0]+r[1],r[2])[n]))
                ax.bar(range(3),heights,bottom=accumulated,color=color,label=label,width=.67)
                accumulated+=heights
            ax.set(xticks=range(3),xticklabels=[f"{x}% Al" for x in comp],ylim=(0,100),
                   ylabel="Fraction of one initial WL carrier (%)",
                   title=f"{carrier.capitalize()} · {'first event in WL' if j==0 else 'final sink after retries'}")
    axs[0,1].legend(fontsize=8,loc="upper right")
    fig.suptitle("300 K · conditional competition · total QD capture rate held fixed")
    fig.savefig(path/"03_branching_300K.png",dpi=165)
    plt.close(fig)

    fig,axs=plt.subplots(2,3,figsize=(12,7),layout="constrained")
    for col,case in enumerate(cases.values()):
        al=int(round(100*case["al_fraction"]))
        e=case["carrier"]["electron"]["cut_reference"]
        h=case["carrier"]["hole"]["origin"]
        g=case["geometry"]
        bottom=g["pitch_nm"]+g["AlGaN_nm"]
        row=e["selected"]
        z=np.asarray(row["z_nm"])-bottom
        a,b=axs[:,col]
        a.plot(z,np.asarray(row["Ec_eV"])-row["energy_eV"],color=COLORS[col],label="Local Ec")
        a.axhline(0,color="#767b80",ls="--",lw=1,label="Selected electron level")
        gap=case["carrier"]["electron"]["WL_minus_QD_eV"]
        if gap is not None:
            a.axhline(-gap,color="#8c4b76",ls=":",lw=1,label="3D QD electron level")
        a.axvspan(0,g["WL_nm"],color="#61a689",alpha=.22,label="WL interval")
        a.set(xlabel="z from WL base (nm)",ylabel="Ec − selected electron level (eV)",
              title=f"{al}% Al · local electron reference")
        a.legend(fontsize=7)
        state=case["states"]["hole"]
        for region,label,color in (("weight_WL","WL","#36745d"),("weight_QD","QD","#ca683d")):
            b.scatter([1000*(h["energy_eV"]-s["energy_eV"]) for s in state],
                      [s[region] for s in state],s=25,label=label,c=color)
        b.axvline(0,color="#767b80",ls="--",lw=1)
        b.set(xlabel="Hole level − selected level (meV)",ylabel="Regional probability",
              ylim=(-.04,1.04),title=f"{al}% Al · 3D hole catalogue")
        b.legend(fontsize=7)
    fig.suptitle("Starting state definitions · no carrier occupation assigned")
    fig.savefig(path/"04_starting_states.png",dpi=165)
    plt.close(fig)

    fig, axs = plt.subplots(2, 3, figsize=(12, 7.5), layout="constrained", sharey=True)
    for col, case in enumerate(cases.values()):
        g = case["geometry"]
        al = int(round(100*case["al_fraction"]))
        base = g["pitch_nm"]+g["AlGaN_nm"]
        for row, carrier in enumerate(CARRIERS):
            ax = axs[row,col]
            ax.axhspan(0, g["WL_nm"], color="#61a689", alpha=.23, label="WL")
            ax.axhspan(-g["AlGaN_nm"], 0, color="#b55530", alpha=.15,
                       label="Insertion interval")
            data = case["carrier"][carrier]
            for direction, color, sym in (("plus", "#256589", "o"), ("minus", "#b2512a", "s")):
                route = data["routes"][direction]
                lo, hi = route["endpoint_window_nm"]
                ax.axhspan(lo-base, hi-base, color=color, alpha=.12)
                for key, linestyle in (("routes", "-"), ("radius_16nm_routes", "--")):
                    route = data[key][direction]
                    p = np.asarray(route["path_xyz_nm"])
                    delta = np.diff(p[:,:2], axis=0)
                    travel = np.r_[0, np.cumsum(np.linalg.norm(delta, axis=1))]
                    barrier = route["barrier_eV"]*1000
                    arrow = "+c" if direction == "plus" else "−c"
                    ax.plot(travel, p[:,2]-base, linestyle, color=color,
                            label=f"{arrow} {barrier:.0f} meV")
                    im = int(np.argmax(route["path_relative_eV"]))
                    ax.plot(travel[im], p[im,2]-base, sym, ms=4, color=color)
            ax.set(xlabel="Distance travelled in plane (nm)", ylabel="z from WL base (nm)",
                   title=f"{carrier.capitalize()} · {al}% Al")
            ax.legend(fontsize=7, loc="lower right", ncols=2)
    fig.suptitle("Path windows and barrier locations · dashed paths restricted to r ≤ 16 nm")
    fig.savefig(path/"05_path_geometry.png", dpi=165)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    args=parser.parse_args()
    source=NEXT/"input"/args.run_id
    output=NEXT/"output"/args.run_id
    variants_path=source/"variants.json"
    variants=json.loads(variants_path.read_text(encoding="utf-8"))
    assert digest(source/"params_snapshot.csv")==variants["params_sha256"]
    reader=run_path(str(NEXT/"output/2026-12-03_InGaN_QD_escape_optics/analyze.py"))
    verifier=run_path(str(NEXT/"output/2026-12-06_1541_QD_In_sensitivity/analyze.py"))
    cases, plot_arrays={},{}
    for name,cfg in variants["cases"].items():
        assert digest(source/f"{name}.nnp")==cfg["sha256"]
        cases[name],field=analyze(name,output,cfg,reader,verifier["verified_qd_values"])
        plot_arrays.update({f"{name}/{k}":v for k,v in field.items()})
    comp=compare(cases)
    figures(output/"visualize",cases,comp)
    plot_arrays["temperature_K"]=TEMPERATURE
    for al,car in comp.items():
        for label,records in car.items():
            for key,value in records.items():
                if isinstance(value,dict):
                    plot_arrays.update({f"{al}/{label}/{key}/{k}":v for k,v in value.items()})
                else:
                    plot_arrays[f"{al}/{label}/{key}"]=value
    np.savez_compressed(output/"directional_plot_data.npz",**plot_arrays)
    summary={
        "input_manifest_sha256":digest(variants_path),"params_sha256":variants["params_sha256"],
        "cases":cases,"rates_assumptions":{"temperature_K":[25,300],
            "frozen_band_temperature_K":25,"time_unit":"inverse of total QD capture rate",
            "prefactor_over_capture":RHO,"sensitivity":LOW_HIGH,
            "common_rates_over_capture":COMMON,"terminal_removal_over_capture":REMOVAL,
            "no_direct_QD_GaN_in_WL_cohort":True,"initial_state":"unit WL; single-carrier effective scenarios",
            "first_order":["upper_GaN", "lower_GaN", "capture_QD", "WL_loss"],
            "terminal_order":STATES,"gaN_arrival_is_not_irreversible":True},
        "at_300K":{al:{carrier:{"first":r["first"][:,-1].tolist(),
                                "terminal":r["terminal"][:,-1].tolist(),
                                "capture_sensitivity":r["capture_sensitivity"][:,-1].tolist(),
                                "capture_only_lower_changed":float(r["only_lower_changed"][-1])}
                       for carrier,r in car.items()} for al,car in comp.items()},
    }
    (output/"directional_summary.json").write_text(
        json.dumps(summary,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8")
    for name,case in cases.items():
        print(name,{label:{d:round(r["barrier_eV"],4) for d,r in item["routes"].items()}
                    for label,item in case["carrier"].items()})
    print(json.dumps(summary["at_300K"],indent=2))


if __name__=="__main__":
    main()
