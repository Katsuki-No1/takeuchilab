from __future__ import annotations

import json

import matplotlib.pyplot as plt
from matplotlib import ticker
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.signal import fftconvolve

from analyze_ple import OUT, REPO, CASES, PLOT, COLORS, old, run_planar
from receiving_level import solve

SOURCE_PL = REPO/"data_PL"/"output"/"2026-12-05_1541_PLE_PL_reference"/"spectra.json"
PL = json.loads(SOURCE_PL.read_text(encoding="utf-8"))
BLUE, RED, TEAL, SAND = COLORS.values()
GREY = "#56677a"


def layers(ax,g):
    pitch, al, wl = (g[k] for k in ("pitch_nm","AlGaN_nm","WL_nm"))
    for i in range(3):
        ax.axvspan(i*pitch,i*pitch+al,color=SAND,alpha=.45,linewidth=0)
        ax.axvspan(i*pitch+al,i*pitch+al+wl,color="#a5d8c9",alpha=.6,linewidth=0)


def label_axes(fig):
    for i,ax in enumerate(fig.axes):
        ax.spines[["top","right"]].set_visible(False)
        if i < 26:
            ax.grid(axis="y",color="#e7edf1",linewidth=.7)
            ax.set_axisbelow(True)


def plots_1d(a,r):
    g=CASES["1541_base"]["geometry"]
    bias=g["pitch_nm"]+g["AlGaN_nm"]
    e,v=(i-1 for i in r["pair"])
    fig, axs=plt.subplots(2,2,figsize=(11,7),layout="constrained")
    b=a["edges"]
    axs[0,0].plot(b[:,0],b[:,1],color=BLUE,label="Conduction band")
    axs[0,0].plot(b[:,0],np.max(b[:,2:],axis=1),color=RED,label="Top valence band")
    axs[0,0].axhline(r["energies_e_eV"][e],ls="--",color=BLUE,label=f"Electron {e+1}")
    axs[0,0].axhline(r["energies_v_eV"][v],ls="--",color=RED,label=f"Valence {v+1}")
    axs[0,0].set(ylabel="Energy (eV)",xlabel="Growth coordinate (nm)",title="A  Band edges and selected states")
    axs[0,0].legend(loc="center left",fontsize=8)
    axs[0,0].text(.98,.96,"beige: AlGaN   green: WL",transform=axs[0,0].transAxes,ha="right",va="top",fontsize=8)
    axs[1,0].plot(a["z"],a["e_density"],color=BLUE,label="Electron")
    axs[1,0].plot(a["z"],a["h_density"],color=RED,label="Hole")
    axs[1,0].set(ylabel="Probability density (nm$^{-1}$)",xlabel="Growth coordinate (nm)",title="B  Normalized growth-axis probability")
    axs[1,0].legend(fontsize=8)
    for ax in axs[:,0]:
        layers(ax,g)
        ax.set_xlim(bias-6,bias+8)
    for energies,idx,c,name in ((a["disp_e"],e,BLUE,"Electron"),(a["disp_v"],v,RED,"Valence")):
        x=energies[:,0]
        y=energies[:,idx+1]-energies[0,idx+1]
        axs[0,1].plot(x,y*1e3,color=c,marker=".",label=name)
    axs[0,1].axvspan(0,.05,color="#d6e4ec",label="Mass estimate interval")
    axs[0,1].set(ylabel="$E(k)-E(0)$ (meV)",xlabel=r"In-plane $k$ (nm$^{-1}$)",title="C  In-plane dispersion by energy rank")
    axs[0,1].legend(fontsize=8)
    c=np.array(r["candidates"])
    for col,name,color in ((3,"In-plane",TEAL),(4,"c axis",RED)):
        axs[1,1].vlines(c[:,2],0,c[:,col],color=color,alpha=.75,label=name)
    axs[1,1].axvline(r["E_wl_sp_eV"],color=GREY,ls="--",label="Selected edge")
    axs[1,1].set(xlim=(r["E_wl_sp_eV"]-.035,np.quantile(c[:,2],.72)+.02),
                 ylabel="$|M|^2$ (eV$^2$ nm$^2$)",xlabel="Photon energy (eV)",title="D  WL transition lines at $k=0$")
    axs[1,1].legend(fontsize=8)
    fig.suptitle("1541 planar WL at 15 K")
    label_axes(fig)
    fig.savefig(PLOT/"01_WL_states_dispersion.png",dpi=180)
    plt.close(fig)


def frozen_coulomb(axes, pe, ph, material_eps, step):
    regular=[np.linspace(grid[0],grid[-1],round((grid[-1]-grid[0])/step)+1) for grid in axes[::-1]]
    mesh=np.stack(np.meshgrid(*regular,indexing="ij"),axis=-1)
    weights=[]
    for p in (pe,ph):
        density=np.maximum(RegularGridInterpolator(axes[::-1],p)(mesh),0)
        weights.append(density/density.sum())
    sp=[grid[1]-grid[0] for grid in regular]
    directions=[np.arange(-len(grid)+1,len(grid))*d for grid,d in zip(regular,sp)]
    dz,dy,dx=np.ogrid[:len(directions[0]),:len(directions[1]),:len(directions[2])]
    r=np.sqrt(directions[0][dz]**2+directions[1][dy]**2+directions[2][dx]**2)
    # Volume-average 1/r for the central Cartesian cell via midpoint quadrature.
    offsets=[(np.arange(12)+.5)/12-.5 for _ in sp]
    zz,yy,xx=np.meshgrid(*(d*f for d,f in zip(sp,offsets)),indexing="ij")
    self_cell=np.mean(1/np.sqrt(zz**2+yy**2+xx**2))
    r[tuple(len(grid)-1 for grid in regular)]=1/self_cell
    energy=(weights[0]*fftconvolve(weights[1],1/r,mode="same")).sum()
    return float(1.43996455/material_eps*energy)


def qd_analysis():
    g=CASES["1541_QD_48"]["geometry"]
    latest=OUT/"1541_QD_48"
    source=latest if (latest/"job_done.txt").exists() and (latest/"bias_00000"/"Quantum"/"active"/"kp6"/"probability_k00000_0048.fld").exists() else old.OUT/"1541_valence24"
    quantum=source/"bias_00000"/"Quantum"/"active"
    ec=old.table(quantum/"Gamma"/"energy_spectrum_k00000.dat")
    v=old.candidate_spectrum(quantum/"kp6",g)
    e_id=int(ec[0,0])
    axes,w,mask,pe,e=old.get_state(quantum/"Gamma",e_id,g)
    e["energy_eV"]=float(ec[0,1])
    x,y,z=axes
    radial=x[None,None,:]**2+y[None,:,None]**2
    near=(mask==3)|((mask==2)&(radial<=(g["D_nm"]/2)**2))
    for row in v:
        _,_,_,vh,_=old.get_state(quantum/"kp6",row["index"],g)
        row["QD_and_underlying_WL_weight"]=float((vh*w)[near].sum())
    selection=[v[0],max(v,key=lambda row:row["weight_QD"]),max(v,key=lambda row:row["QD_and_underlying_WL_weight"])]
    selected={}
    xz={}
    for label, row in zip(("highest_valence","most_QD_weight","most_QD_or_WL_under_dot"),selection):
        _,_,_,ph,_=old.get_state(quantum/"kp6",row["index"],g)
        eps=(CASES["1541_base"]["actual_material_values"]["WL_In20"]["epsilon_parallel"]*
             CASES["1541_base"]["actual_material_values"]["WL_In20"]["epsilon_perpendicular"]**2)**(1/3)
        opt=old.transition(quantum,e,row,g)
        selected[label]={"state":row,"transition":opt,
                         "frozen_density_direct_coulomb_eV":[frozen_coulomb(axes,pe,ph,eps,s) for s in (.30,.22)],
                         "uniform_epsilon":eps}
        xz[label]=(old.weights(y)[None,:,None]*ph).sum(axis=1)
    xz_e=(old.weights(y)[None,:,None]*pe).sum(axis=1)
    fig,axs=plt.subplots(2,2,figsize=(10,7),layout="constrained",sharex=True,sharey=True)
    y0=np.argmin(abs(y))
    for ax,((label,density),title) in zip(axs.flat,zip(
            [("Electron",xz_e),*xz.items()],["QD electron","Highest valence state","Largest QD weight","Largest QD + underlying WL weight"])):
        m=ax.pcolormesh(x,z,density,shading="auto",cmap="magma")
        ax.contour(x,z,(mask[:,y0,:]==3).astype(float),levels=[.5],colors="white",linewidths=.8)
        ax.axhspan(g["pitch_nm"]+g["AlGaN_nm"],g["pitch_nm"]+g["AlGaN_nm"]+g["WL_nm"],alpha=.17,color="cyan")
        ax.set(title=title,xlabel="Lateral x (nm)",ylabel="Growth z (nm)")
        fig.colorbar(m,ax=ax,label=r"$\int|\psi|^2dy$ (nm$^{-2}$)")
    fig.suptitle(f"1541 3D QD at 15 K · {len(v)} valence states examined")
    fig.savefig(PLOT/"02_QD_charge_distributions.png",dpi=170)
    plt.close(fig)
    np.savez_compressed(OUT/"qd_plot_data.npz",x=x,z=z,probability_e=xz_e,qd_outline=mask[:,y0,:]==3,**xz)
    rec={"source":str(source.relative_to(REPO)),"electron":e,"all_valence":v,"selected":selected,
         "note":"Plots integrate out y. Three pairs considered. Frozen-density direct Coulomb expectation uses sampled single-particle densities in the same finite quantum region, with uniform effective static permittivity. It is not a variational 3D exciton binding energy."}
    (OUT/"qd.json").write_text(json.dumps(rec,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print("QD",source.name,len(v),[(key,val["state"]["index"],val["state"]["weight_QD"]) for key,val in selected.items()])
    return rec


def local_comparison(qd):
    source=REPO/qd["source"]
    g=CASES["1541_base"]["geometry"]
    mats=CASES["1541_QD_48"]["actual_material_values"]
    (x,y,z),name,ec,ev=old.device(source)
    b=g["pitch_nm"]+g["AlGaN_nm"]
    top=b+g["WL_nm"]
    samples=[]
    for i,j in ((np.argmin(abs(x-g["D_nm"]/2-2)),np.argmin(abs(y))),
                (np.argmin(abs(x-g["D_nm"]/2-5)),np.argmin(abs(y))),
                (np.argmin(abs(x)),np.argmin(abs(y-g["D_nm"]/2-4)))):
        for margin in (3.5,4.5):
            use=(z>=b-margin)&(z<=top+margin)
            line=name[use,j,i]
            wl=(line=="WL_In20")
            cb=ec[use,j,i]
            vb=ev[use,j,i]
            masses_e=np.array([mats[m]["me_parallel"] for m in line])
            masses_h=np.array([-1/(mats[m]["A1"]+mats[m]["A3"]) for m in line])
            ee,er,idx,d,ef=solve(z[use],cb,masses_e,wl)
            hh,hr,jdx,dh,hf=solve(z[use],-vb,masses_h,wl)
            samples.append(dict(xy_nm=[float(x[i]),float(y[j])],margin_nm=margin,z_nm=z[use].tolist(),
                Ec_eV=cb.tolist(),Ev_top_eV=vb.tolist(),e_all_energy_eV=ee.tolist(),h_all_valence_energy_eV=(-hh).tolist(),
                e_all_WL_weights=er.tolist(),h_all_WL_weights=hr.tolist(),
                e_idx0=idx,h_idx0=jdx,e_eV=float(ee[idx]) if idx is not None else None,
                v_eV=float(-hh[jdx]) if jdx is not None else None,
                e_density=(ef[:,idx]**2/d).tolist() if idx is not None else None,
                h_density=(hf[:,jdx]**2/dh).tolist() if jdx is not None else None))
    (OUT/"local_3d_profiles.json").write_text(json.dumps({"data":samples,
        "method":"Cross-check on saved 3D fields using cell averages and scalar c-axis effective mass for both carriers; the hole mass approximates the A/HH branch on the top local valence edge. Hard walls with shown margins. This is separate from the full planar 6-band result."},indent=2,allow_nan=False)+"\n")
    return samples


def overview(planar, qd, loc):
    fig,axs=plt.subplots(2,1,figsize=(10,6.3),layout="constrained")
    model=planar["1541_base"]
    pl=PL["data"]["15"]
    q=qd["selected"]["highest_valence"]
    q_energy=q["transition"]["E_e_minus_E_v_eV"]
    q_corr=q_energy-q["frozen_density_direct_coulomb_eV"][1]
    w0=model["E_wl_sp_eV"]
    w1=w0-model["exciton"]["binding_eV"]
    ga=model["unstrained_GaN_eV"]
    colors=[RED,TEAL,BLUE]
    cols=[(q_energy,q_corr),(w0,w1),(ga,ga)]
    for ax in axs:
        ax.axvspan(min(pl["photon_energy_eV"]),max(pl["photon_energy_eV"]),color="#ecf1f5",alpha=.55)
        ax.plot(pl["photon_energy_eV"],np.asarray(pl["integrated_counts_per_original_bin"])/1e3,color="#273743",label="1541 TRPL 15 K · total after peak")
        ax.axvline(pl["maximum_energy_eV"],color="#273743",ls=":",lw=1.2,label="Measured PL maximum")
        for idx,((bare,corr),colour) in enumerate(zip(cols,colors)):
            ax.axvline(bare,color=colour,lw=1.6,label=["QD e → WL h (3D)","WL optical edge (1D)","GaN band gap"][idx])
            if corr!=bare:
                ax.axvline(corr,color=colour,ls="--",lw=1)
        ax.axhline(0,color=GREY,lw=.5)
        ax.set(ylabel="$10^3$ counts / original bin",xlabel="Photon energy (eV)")
    axs[0].set(xlim=(min(q_corr, min(pl["photon_energy_eV"]))-.04,ga+.08),title="A  Measured spectrum and calculated transition energies")
    axs[0].legend(loc="upper right",ncol=2,fontsize=8)
    axs[1].set(xlim=(2.06,2.54),title="B  Emission range · dashed red shows the direct Coulomb estimate")
    fig.suptitle("1541 at 15 K · common photon energy axis")
    label_axes(fig)
    fig.savefig(PLOT/"03_PL_and_optical_edges.png",dpi=180)
    plt.close(fig)

    fig,axs=plt.subplots(1,2,figsize=(11,4.8),layout="constrained")
    groups=[("WL thickness (nm)",["1541_thin","1541_base","1541_thick"],"wl_width_nm"),
            ("WL indium fraction (%)",["1541_in15","1541_base","1541_in25"],"in_fraction"),
            ("Insert Al fraction (%)",["1541_al0","1541_base","1541_al20"],"al_fraction")]
    xlabels=[]
    xx=[]
    for i,(name,keys,key) in enumerate(groups):
        for j,k in enumerate(keys):
            if k not in planar: continue
            row=planar[k]
            x=4*i+j
            xx.append(x)
            v=row[key]*(100 if "fraction" in key else 1)
            xlabels.append(f"{v:g}")
            val=row["E_wl_sp_eV"]
            axs[0].plot(x,val,"o",color=TEAL,label="Single-particle" if x==0 else None)
            if row["exciton"]:
                axs[0].plot(x,val-row["exciton"]["binding_eV"],"s",color=RED,label="With 1D exciton estimate" if x==0 else None)
        axs[0].text(4*i+1,.04,name,ha="center",transform=axs[0].get_xaxis_transform(),fontsize=8)
    axs[0].set(ylabel="WL optical edge (eV)",title="A  1541 sensitivity at 15 K")
    axs[0].set_xticks(xx,xlabels)
    bottom, top = axs[0].get_ylim()
    axs[0].set_ylim(bottom-.065,top)
    axs[0].legend(fontsize=8)
    for sample,color in (("1537",BLUE),("1541",TEAL),("1542",RED)):
        rr=sorted([(row["temperature_K"],row["E_wl_sp_eV"]) for key,row in planar.items()
                   if row["sample"]==sample and (key.endswith("K") or key=="1541_base")])
        axs[1].plot(*zip(*rr),marker="o",color=color,label=sample)
    axs[1].set(xlabel="Temperature (K)",ylabel="WL optical edge (eV)",title="B  Planar WL across samples")
    axs[1].legend()
    label_axes(fig)
    fig.savefig(PLOT/"04_optical_edge_sensitivity.png",dpi=180)
    plt.close(fig)

    fig,axs=plt.subplots(2,3,figsize=(12,6),layout="constrained",sharex=True)
    for j in range(3):
        for row in loc[2*j:2*j+2]:
            z=np.array(row["z_nm"])
            axs[0,j].plot(z,row["Ec_eV"],color=BLUE)
            axs[1,j].plot(z,row["Ev_top_eV"],color=RED)
            for ax,key in zip(axs[:,j],("e_eV","v_eV")):
                if row[key] is not None:
                    ax.axhline(row[key],ls="--" if row["margin_nm"]==3.5 else ":",color=GREY,label=f'{row["margin_nm"]:g} nm')
                layers(ax,CASES["1541_base"]["geometry"])
                ax.set(xlim=(z.min(),z.max()))
        axs[0,j].set(title="x, y = "+", ".join(f"{x:.2f}" for x in row["xy_nm"])+" nm")
        axs[1,j].set(xlabel="Growth coordinate (nm)")
        axs[0,j].legend(fontsize=8)
    for ax in axs[:,0]:
        ax.set(ylabel="Energy (eV)")
    fig.suptitle("1541 · near-WL profiles from the 3D band structure")
    label_axes(fig)
    fig.savefig(PLOT/"05_3D_WL_profile_comparison.png",dpi=180)
    plt.close(fig)

    combined={}
    for t,key in [(15,"1541_base"),(150,"1541_150K"),(300,"1541_300K")]:
        if key not in planar: continue
        row=planar[key]
        PL_peak=PL["data"][str(t)]["maximum_energy_eV"]
        binding=(row["exciton"] or {}).get("binding_eV",0)
        combined[t]={"peak_eV":PL_peak,"WL_opt_minus_PL_uncorrected_eV":row["E_wl_sp_eV"]-PL_peak,
                     "WL_opt_minus_PL_with_estimated_binding_eV":row["E_wl_sp_eV"]-binding-PL_peak,
                     "GaN_gap_minus_PL_eV":row["unstrained_GaN_eV"]-PL_peak}
    (OUT/"PL_comparison.json").write_text(json.dumps({"reference":str(SOURCE_PL.relative_to(REPO)),
        "data":combined,"note":"GaN reference is the simulated band gap. PL peak is the maximum of original bins in pre-existing post-peak integrated TRPL without an additional fit or normalization."},indent=2)+"\n")


def main():
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.titleweight":"bold"})
    planar, arrays=run_planar()
    plots_1d({key.removeprefix("1541_base_"):value for key,value in arrays.items() if key.startswith("1541_base_")},planar["1541_base"])
    qd=qd_analysis()
    loc=local_comparison(qd)
    overview(planar,qd,loc)


if __name__=="__main__":
    main()

