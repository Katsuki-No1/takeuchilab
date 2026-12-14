"""Compare local WL recapture with inter-size WL recapture on the same TEM mixture."""
import hashlib
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import expm
from scipy.optimize import least_squares
from scipy.special import ndtr

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[2]
sys.path.insert(0,str(ROOT/"scripts"))
from fit_1541_two_state import cw_measurement

RUN=OUT.name
NN=ROOT/"nextnano/output"/RUN
LEVELS=NN/"levels.json"
TEM=ROOT/"nextnano/input"/RUN/"variants.json"
PL0=OUT.parent/"2026-12-10_1541_two_state"
KB=8.617333262145e-5
HC=1239.841984
BASE=dict(attempt_ns=1000.,capture_ns=.1,wl_loss_ns=.1,sigma_eV=.06)
BANDS=((505,525),(545,575))
REGIMES=("Local return only","Shared WL")
COLOR=("#355b84","#bb4b33")
BT=("Short 505–525 nm","Long 545–575 nm")

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def inputs():
    manifest=json.loads(TEM.read_text())
    levels=json.loads(LEVELS.read_text())
    rows=[levels[f"1541_Al10_bin{k}.25K"] for k in range(1,5)]
    source=ROOT/manifest["TEM_path"]
    assert sha(source)==manifest["TEM_sha256"]
    records=manifest["TEM_rows"]
    counts=np.array([[sum(r["group"]==g and r["bin"]==k for r in records)
                      for k in range(1,5)] for g in ("10nm","5nm")])
    cfg={"gap":np.array([r["WL_minus_QD_eV"] for r in rows]),
         "photon":np.array([r["photon_eV"] for r in rows]),
         "opt":np.array([r["radiative_proxy"] for r in rows])}
    cfg["opt"]/=np.median(cfg["opt"])
    cw,cw_meta=cw_measurement()
    archive=json.loads((PL0/"summary.json").read_text())
    traces={}
    with np.load(PL0/"plot_data.npz") as npz:
        for label,meta in archive["trpl"].items():
            t=int(label)
            assert sha(ROOT/meta["path"])==meta["sha256"]
            p=f"TRPL/{t}/"
            src={k:npz[p+k] for k in ("time","wave","raw","corrected","v","fit_rows","ref","edges")}
            w=src["wave"]
            masks=np.array([(w>=a)&(w<b) for a,b in BANDS])
            # Validate the archived preprocessing against the raw snapshots.
            scalar=src["v"][src["ref"]].mean()/len(w)
            np.testing.assert_allclose(src["v"],src["raw"].sum(axis=1))
            np.testing.assert_allclose(src["corrected"],src["raw"]-scalar)
            np.testing.assert_array_equal(src["ref"],(src["time"]>=950)&(src["time"]<=990))
            dt=src["time"]-meta["peak_stored_ns"]
            np.testing.assert_array_equal(src["fit_rows"],(dt>=10)&(dt<=400))
            y=np.stack([src["corrected"][:,mask].sum(axis=1) for mask in masks])
            src.update(masks=masks,all_bands=y,y=y[:,src["fit_rows"]],time_rel=dt,
                       tfit=dt[src["fit_rows"]],scalar=scalar)
            src["edges0"]=src["edges"]-src["edges"][0]
            traces[t]=src
    return manifest,levels,rows,counts,cfg,cw,cw_meta,archive,traces

def generator(temp,p,cfg,f,m,opt):
    rad0,n0,amp=np.exp(p[:3])
    ea=p[3]
    gamma=rad0*cfg["opt"]
    nr=n0+amp*np.exp(-ea/(KB*temp))
    escape=opt["attempt_ns"]*np.exp(-cfg["gap"]/(KB*temp))
    c,ell=opt["capture_ns"],opt["wl_loss_ns"]
    emit=np.diag(-(gamma+nr+escape))
    if m==0:
        a=np.block([[emit,c*np.eye(4)],[np.diag(escape),-(c+ell)*np.eye(4)]])
    else:
        a=np.block([[emit,c*f[:,None]],[escape[None,:],np.array([[-(c+ell)]])]])
    return a,gamma,escape,nr

def profile(a,f,edges):
    initial=np.r_[f,np.zeros(len(a)-4)]
    edges=np.asarray(edges,dtype=float)
    val,v=np.linalg.eig(a)
    if np.linalg.cond(v)<1e8 and max(abs(val.imag))<1e-10:
        # Exact time-bin average for each exponential eigenmode.
        widths=np.diff(edges)
        u=val.real[:,None]*widths
        avg=np.exp(val.real[:,None]*edges[:-1])*np.expm1(u)/u
        pop=(v[:4]@(np.linalg.solve(v,initial)[:,None]*avg)).real
    else:
        # Handle a repeated rate without relying on eigenvector separation.
        def integral(t):
            return np.linalg.solve(a,(expm(t*a)@initial)-initial)
        pop=np.diff(np.stack([integral(t)[:4] for t in edges],axis=1),axis=1)/np.diff(edges)
    if np.min(pop)<-1e-9:
        raise ValueError("negative population")
    return pop

def band_weight(cfg,opt):
    sigma=opt["sigma_eV"]
    return np.array([ndtr((HC/a-cfg["photon"])/sigma)-ndtr((HC/b-cfg["photon"])/sigma)
                     for a,b in BANDS])

def affine(y,s):
    centered=s-s.mean(axis=1,keepdims=True)
    scale=np.maximum(0,np.sum(centered*(y-y.mean(axis=1,keepdims=True)),axis=1)/
                     np.maximum(np.sum(centered**2,axis=1),1e-32))
    offset=y.mean(axis=1)-scale*s.mean(axis=1)
    return scale[:,None]*s+offset[:,None],scale,offset

def evaluate(p,cfg,f,m,opt,cw_t,traces,tr_t):
    cw=[]
    tr={}
    w=band_weight(cfg,opt)
    for t in cw_t:
        a,g,_,_=generator(t,p,cfg,f,m,opt)
        pop=np.linalg.solve(-a,np.r_[f,np.zeros(len(a)-4)])[:4]
        cw.append(float(g@pop))
    for t in tr_t:
        a,g,_,_=generator(t,p,cfg,f,m,opt)
        r=traces[t]
        pop=profile(a,f,r["edges0"])
        s=w@(g[:,None]*pop)
        pred,scale,offset=affine(r["y"],s)
        tr[t]={"prediction":pred,"shape":s,"population":pop,"scale":scale,"offset":offset}
    return np.array(cw),tr

def fit(cfg,f,m,opt,cw,traces,ct,tt,mode="joint"):
    mask=np.isin(cw[:,0],ct)
    z=np.log(cw[mask,-1])
    tlist=sorted(tt)
    use_cw=mode!="TRPL"
    use_tr=mode!="CWPL"
    def residual(p):
        pred,w=evaluate(p,cfg,f,m,opt,cw[mask,0] if use_cw else [],
                         traces,tlist if use_tr else [])
        pieces=[]
        if use_cw:
            diff=np.log(pred)-z
            pieces.append((diff-diff.mean())*.4342944819/np.sqrt(len(z)))
        if use_tr:
            errors=np.stack([(w[t]["prediction"]-traces[t]["y"])/
                               np.ptp(traces[t]["y"],axis=1)[:,None] for t in tlist])
            pieces.append(errors.flatten()/np.sqrt(errors.size))
        return np.concatenate(pieces)
    lo=np.r_[np.log([1e-6,1e-6,1e-5]),.004]
    hi=np.r_[np.log([.5,.2,5.]),.25]
    starts=[np.r_[np.log([.002,.003,.05]),.045],np.r_[np.log([.006,.001,.8]),.080],
            np.r_[np.log([.0003,.009,.008]),.014]]
    candidates=[least_squares(residual,s,bounds=(lo,hi),max_nfev=120,ftol=2e-7)
                for s in starts]
    best=min(candidates,key=lambda r:r.cost)
    assert best.success,best.message
    cw_pred,tr=evaluate(best.x,cfg,f,m,opt,cw[:,0],traces,sorted(traces))
    scale=float(np.exp(np.mean(np.log(cw[mask,-1]/cw_pred[mask]))))
    return {"p":best.x,"cw_raw_yield":cw_pred,"cw_counts":cw_pred*scale,
            "cw_scale":scale,"tr":tr,"objective":float(2*best.cost),
            "at_bound":np.flatnonzero((best.x-lo<1e-5)|(hi-best.x<1e-5)).tolist()}

def score(pred,cw,traces):
    cw_error=pred["cw_counts"]/cw[:,-1]-1
    tr_error=np.array([np.sqrt(np.mean((r["prediction"]-traces[t]["y"])**2,axis=1))/
                       np.ptp(traces[t]["y"],axis=1) for t,r in sorted(pred["tr"].items())])
    return cw_error,tr_error

def first_cross(p,cfg,f,opt,temp,direction):
    a,g,e,nr=generator(temp,p,cfg,f,1,opt)
    dest=np.arange(2,4) if direction==0 else np.arange(0,2)
    keep=np.array([i for i in range(5) if i not in dest])
    initial=np.r_[f,np.zeros(1)][keep]
    t=np.linalg.solve(-a[np.ix_(keep,keep)],initial/initial.sum())
    reach=float((a[np.ix_(dest,keep)]@t).sum())
    return reach,float((e[keep[:2]]/(e[keep[:2]]+g[keep[:2]]+nr) @
                       (initial[:2]/initial[:2].sum())))

def save(fig,name):
    fig.savefig(OUT/"visualize"/(name+".png"),dpi=165)
    plt.close(fig)

def make_figures(ctx,full,cverrors,hold,grid,kin,probe):
    manifest,levels,rows,counts,cfg,cw,_,archive,traces=ctx
    fig,axs=plt.subplots(2,2,figsize=(11,8),layout="constrained")
    ax=axs[0,0]
    for k in range(1,5):
        for g,marker in [("10nm","o"),("5nm","s")]:
            rr=[r for r in manifest["TEM_rows"] if r["bin"]==k and r["group"]==g]
            ax.scatter([r["D_nm"] for r in rr],[r["h_nm"] for r in rr],marker=marker,c=f"C{k-1}",
                       alpha=.63,label=g if k==1 else None)
        ax.scatter(rows[k-1]["TEM"]["D_nm"],rows[k-1]["TEM"]["h_nm"],marker="*",s=200,c=f"C{k-1}",edgecolor="k")
    ranks=[r["V_proxy_nm3"] for r in manifest["TEM_rows"]]
    cuts=[(ranks[k-1]+ranks[k])/2 for k in (10,20,30)]
    x=np.linspace(10,40,300)
    for cut in cuts: ax.plot(x,6*cut/(np.pi*x*x),":",color=".55",lw=.8)
    ax.set(xlabel="TEM diameter (nm)",ylabel="TEM height (nm)",ylim=(2.9,7.15),title="A  Measured pairs and simulation representatives")
    ax.legend(frameon=False)
    ax=axs[0,1]
    for i,g in enumerate(("10nm","5nm")):
        ax.bar(np.arange(1,5)+(.18 if i else -.18),counts[i],width=.33,label=g)
    ax.set(xlabel="Volume rank bin (1–2 small, 3–4 large)",ylabel="Measured dots",xticks=range(1,5),
           title="B  Counts retained by source label")
    ax.legend(frameon=False)
    ax=axs[1,0]; ax2=ax.twinx()
    ax.plot(range(1,5),HC/cfg["photon"],"o-",color="#166f7c",label="Transition")
    ax2.plot(range(1,5),1000*cfg["gap"],"s--",color="#a24a20",label="Electron QD–WL gap")
    ax.set(xlabel="Volume rank bin",ylabel="Transition (nm)",xticks=range(1,5),title="C  nextnano at 25 K")
    ax2.set_ylabel("WL level minus QD level (meV)",color="#a24a20")
    ax.legend(loc="upper left",frameon=False)
    ax=axs[1,1]; ax2=ax.twinx()
    lam=np.linspace(490,600,550); en=HC/lam
    f=counts.sum(axis=0)/counts.sum()
    lines=np.exp(-.5*((en[None,:]-cfg["photon"][:,None])/BASE["sigma_eV"])**2)*HC/lam**2
    spectrum=(f*cfg["opt"])@lines
    ax.plot(lam,spectrum/spectrum.max(),c="#1d6c67",label="Model envelope at initial population")
    r=traces[50]; early=(r["time_rel"]>=10)&(r["time_rel"]<=50)
    actual=r["corrected"][early].sum(axis=0)
    ax2.plot(r["wave"],actual,c=".42",alpha=.65,label="50 K TRPL, +10 to +50 ns")
    for a,b in BANDS: ax.axvspan(a,b,color="#dfaf5a",alpha=.22)
    ax.axvline(float(cw[0,1]),c="#804c97",ls=":",label="25 K CWPL peak")
    ax.set(xlabel="Wavelength (nm)",ylabel="Model / maximum",title="D  Predicted envelope and measured windows")
    ax2.set_ylabel("TRPL summed counts",color=".36")
    ax.legend(loc="upper right",fontsize=8,frameon=False)
    ax2.legend(loc="center right",fontsize=8,frameon=False)
    save(fig,"01_size_and_optics")

    fig,axs=plt.subplots(2,2,figsize=(11,7.3),layout="constrained")
    ax=axs[0,0]
    norm=cw[0,-1]
    ax.semilogy(cw[:,0],cw[:,-1]/norm,"ko",ms=4,label="CWPL measured")
    for m,p in enumerate(full):
        ax.semilogy(cw[:,0],p["cw_counts"]/norm,c=COLOR[m],lw=2 if m==0 else 1.5,
                    ls="-" if m==0 else "--",label=REGIMES[m])
        ax.semilogy(cw[:,0],hold[m]["cw_counts"]/norm,"x",c=COLOR[m],ms=5)
    ax.set(xlabel="Temperature (K)",ylabel="Integrated intensity / measured 25 K",
           title="A  CWPL thermal quenching (× held-out temperature)")
    ax.legend(frameon=False,fontsize=8)
    ax=axs[0,1]
    for m,(ce,te) in enumerate(cverrors):
        ax.plot(cw[:,0],100*ce,"o-" if m==0 else "x--",color=COLOR[m],label=REGIMES[m])
    ax.axhline(0,color=".6",lw=.8)
    ax.set(xlabel="Temperature (K)",ylabel="Relative error (%)",title="B  CWPL held-out prediction")
    ax.legend(frameon=False,fontsize=8)
    for band,ax in enumerate(axs[1]):
        for m,(ce,te) in enumerate(cverrors):
            ax.plot(sorted(traces),100*te[:,band],"o-" if m==0 else "x--",c=COLOR[m],label=REGIMES[m])
        ax.set(xlabel="Temperature (K)",ylabel="RMSE / observed range (%)",title=f"{'CD'[band]}  TRPL held out | {BT[band]}")
        ax.legend(frameon=False,fontsize=8)
    save(fig,"02_agreement")

    ts=sorted(traces)
    fig,axs=plt.subplots(2,len(ts)//2,figsize=(15,6),layout="constrained")
    for ax,t in zip(axs.flat,ts):
        r=traces[t]
        for b in range(2):
            ymin=r["y"][b].min()
            denom=np.ptp(r["y"][b])
            offset=b*1.15
            ax.plot(r["tfit"],(r["y"][b]-ymin)/denom+offset,".",color=".48",ms=2,alpha=.65)
            for m in range(2):
                ax.plot(r["tfit"],(hold[m]["tr"][t]["prediction"][b]-ymin)/denom+offset,
                        c=COLOR[m],ls="-" if m==0 else "--",lw=1.2,label=REGIMES[m] if b==0 else None)
        ax.set(title=f"{t} K",xlabel="After V maximum (ns)",ylim=(-.15,2.3),
               yticks=[.4,1.55],yticklabels=["Short","Long"],xlim=(10,400))
    axs[0,0].legend(fontsize=7,frameon=False,loc="upper right")
    fig.suptitle("1541 TRPL | measured points and held-out-temperature kinetic shapes\nEach band scaled by its measured range and vertically separated")
    save(fig,"03_trpl_all_temperatures")

    t=150;r=traces[t];meta=archive["trpl"][str(t)]
    fig,axs=plt.subplots(2,2,figsize=(11,7.5),layout="constrained")
    ax=axs[0,0]
    im=ax.pcolormesh(r["wave"],r["time"],r["raw"],shading="auto",cmap="magma")
    for lo,hi in BANDS: ax.axvspan(lo,hi,facecolor="none",edgecolor="cyan",lw=1)
    start,stop=meta["peak_stored_ns"]+np.array([10,400])
    ax.axhspan(start,stop,color="white",alpha=.1)
    ax.axhspan(950,990,color="#95e8f9",alpha=.32)
    ax.set(xlabel="Wavelength (nm)",ylabel="Stored time (ns)",title="A  Raw TRPL image at 150 K")
    fig.colorbar(im,ax=ax,label="Counts")
    ax=axs[0,1]
    ax.plot(r["time"],r["v"],c=".25",label="Raw sum over 640 pixels")
    ax.scatter(r["time"][r["ref"]],r["v"][r["ref"]],s=9,c="#b34d29",label="950–990 ns samples")
    ax.axhline(r["scalar"]*len(r["wave"]),color="#227679",ls="--",label="Mean V in reference")
    ax.axvspan(start,stop,color="#a8bfd7",alpha=.25,label="10–400 ns after V maximum")
    ax.set(xlabel="Stored time (ns)",ylabel="Counts, wavelength sum",
           title=f"B  Scalar subtracted per pixel = {r['scalar']:.2f} counts")
    ax.legend(fontsize=7,frameon=False)
    for band,ax in enumerate(axs[1]):
        ax.plot(r["time_rel"],r["all_bands"][band],c=".35",lw=.9,label="After scalar subtraction")
        ax.scatter(r["tfit"],r["y"][band],s=5,c="#1b658c",label="Analysis rows")
        ax.set(xlabel="After V maximum (ns)",ylabel="Band counts",title=f"{'CD'[band]}  {BT[band]}")
        ax.legend(fontsize=8,frameon=False)
    save(fig,"04_trpl_processing")

    fig,axs=plt.subplots(1,2,figsize=(11,4),layout="constrained")
    for d,label in enumerate(("Small → large","Large → small")):
        axs[0].semilogy(grid,kin[d,:,0],label=label,lw=2)
        axs[0].semilogy(grid,probe[d,:,0],ls="--",color=f"C{d}",label=label+" (10× attempt)")
    axs[0].set(xlabel="Temperature (K)",ylabel="First arrival probability",title="A  Conditional cross-size arrivals",ylim=(1e-19,1.2))
    axs[0].legend(fontsize=8,frameon=False)
    for i in range(4):
        axs[1].semilogy(grid,BASE["attempt_ns"]*np.exp(-cfg["gap"][i]/(KB*grid)),label=f"Bin {i+1}")
    axs[1].set(xlabel="Temperature (K)",ylabel="Escape rate (ns$^{-1}$)",title="B  Thermal emission into WL electron states",ylim=(1e-16,1e2))
    axs[1].legend(fontsize=8,frameon=False)
    save(fig,"05_transfer_prediction")

def main():
    (OUT/"visualize").mkdir(exist_ok=True)
    ctx=inputs()
    manifest,levels,rows,counts,cfg,cw,cwm,archive,traces=ctx
    f=counts.sum(axis=0)/counts.sum()
    temps=np.union1d(cw[:,0],sorted(traces))
    full=[]; hold=[]; cverrors=[]; stats={}; arrays={}
    folds=[temps[i::3] for i in range(3)]
    for m,name in enumerate(REGIMES):
        x=fit(cfg,f,m,BASE,cw,traces,cw[:,0],traces)
        full.append(x)
        h={"cw_counts":np.full(len(cw),np.nan),"tr":{}}
        fitted=[]
        for fold in folds:
            tr_train=set(traces)-set(fold)
            ct=np.setdiff1d(cw[:,0],fold)
            z=fit(cfg,f,m,BASE,cw,traces,ct,tr_train)
            mask=np.isin(cw[:,0],fold)
            h["cw_counts"][mask]=z["cw_counts"][mask]
            h["tr"].update({t:z["tr"][t] for t in traces if t in fold})
            fitted.append({"temperature_K":fold.tolist(),"p":z["p"].tolist(),"cw_scale":z["cw_scale"],
                           "at_bound":z["at_bound"]})
        assert np.isfinite(h["cw_counts"]).all() and set(h["tr"])==set(traces)
        hold.append(h)
        cverrors.append(score(h,cw,traces))
        fit_cw,fit_tr=score(x,cw,traces)
        cv_cw,cv_tr=cverrors[-1]
        tr_only=fit(cfg,f,m,BASE,cw,traces,cw[:,0],traces,"TRPL")
        cw_only=fit(cfg,f,m,BASE,cw,traces,cw[:,0],traces,"CWPL")
        def metrics(c,t):
            return dict(CW_relative_RMSE=float(np.sqrt(np.mean(c**2))),
                        TRPL_median_NRMSE_by_band=np.median(t,axis=0).tolist(),
                        TRPL_median_pooled=float(np.median(np.sqrt(np.mean(t**2,axis=1)))))
        stats[name]={"fit":metrics(fit_cw,fit_tr),"holdout":metrics(cv_cw,cv_tr),
                     "rates":{"rad_scale_ns":float(np.exp(x["p"][0])),"nonrad_0_ns":float(np.exp(x["p"][1])),
                              "nonrad_prefactor_ns":float(np.exp(x["p"][2])),"nonrad_activation_eV":float(x["p"][3]),
                              "parameters_at_bound_zero_based":x["at_bound"]},
                     "p":x["p"].tolist(),"cw_scale":x["cw_scale"],"folds":fitted,
                     "CWPL_only":metrics(*score(cw_only,cw,traces)),
                     "TRPL_only":metrics(*score(tr_only,cw,traces))}
        arrays[f"{m}/cw_fit"]=x["cw_counts"]
        arrays[f"{m}/cw_holdout"]=h["cw_counts"]
        arrays[f"{m}/cw_yield"]=x["cw_raw_yield"]
        arrays[f"{m}/cw_holdout_error"]=cv_cw
        arrays[f"{m}/tr_holdout_error"]=cv_tr
        for name2,run in (("fit",x),("holdout",h)):
            for t,r in run["tr"].items():
                arrays.update({f"{m}/{name2}/{t}/{k}":v for k,v in r.items()})
    sens={}
    for tag,weights,opt in [
        ("10nm only",counts[0]/counts[0].sum(),BASE),
        ("5nm only",counts[1]/counts[1].sum(),BASE),
        ("sigma 40 meV",f,{**BASE,"sigma_eV":.04}),
        ("sigma 90 meV",f,{**BASE,"sigma_eV":.09}),
        ("attempt 10x",f,{**BASE,"attempt_ns":1e4}),
    ]:
        sens[tag]={}
        for m,name in enumerate(REGIMES):
            trial=fit(cfg,weights,m,opt,cw,traces,cw[:,0],traces)
            c,tr=score(trial,cw,traces)
            sens[tag][name]=dict(CW_relative_RMSE=float(np.sqrt(np.mean(c**2))),
                                 TRPL_median_pooled=float(np.median(np.sqrt(np.mean(tr**2,axis=1)))),
                                 p=trial["p"].tolist())
    # The prior reference geometry used the narrower original cell.
    old_anchor_eV=2.407980
    anchor_shift=old_anchor_eV-levels["1541_Al10_anchor.25K"]["photon_eV"]
    shift_cfg={**cfg,"photon":cfg["photon"]+anchor_shift}
    sens["rigid optical shift from previous anchor"]={"energy_shift_eV":anchor_shift}
    for m,name in enumerate(REGIMES):
        trial=fit(shift_cfg,f,m,BASE,cw,traces,cw[:,0],traces)
        c,tr=score(trial,cw,traces)
        sens["rigid optical shift from previous anchor"][name]=dict(
            CW_relative_RMSE=float(np.sqrt(np.mean(c**2))),
            TRPL_median_pooled=float(np.median(np.sqrt(np.mean(tr**2,axis=1)))),
            p=trial["p"].tolist())
    grid=np.arange(15.,301.)
    kin=np.array([[first_cross(full[1]["p"],cfg,f,BASE,t,d) for t in grid] for d in range(2)])
    probe=np.array([[first_cross(full[1]["p"],cfg,f,{**BASE,"attempt_ns":1e4},t,d) for t in grid] for d in range(2)])
    # Verify the isolated difference in transfer topology and corresponding population balance.
    for m in range(2):
        a,g,_,nr=generator(300,full[m]["p"],cfg,f,m,BASE)
        np.testing.assert_allclose(a.sum(axis=0),-np.r_[g+nr,np.full(len(a)-4,BASE["wl_loss_ns"])])
        z=np.r_[f*np.exp((cfg["gap"]-cfg["gap"].max())/(KB*300)),
                  np.full(len(a)-4,BASE["attempt_ns"]/BASE["capture_ns"]*
                          np.exp(-cfg["gap"].max()/(KB*300)))*(f if m==0 else 1)]
        a0=a+np.diag(np.r_[g+nr,np.full(len(a)-4,BASE["wl_loss_ns"])])
        np.testing.assert_allclose(a0@z,0,atol=1e-12)
        np.testing.assert_allclose(profile(a,f,[0.,5.,10.])[:,0],
                    np.linalg.solve(a,(expm(5*a)-np.eye(len(a)))@np.r_[f,np.zeros(len(a)-4)])[:4]/5,
                    atol=1e-10)
    make_figures(ctx,full,cverrors,hold,grid,kin,probe)
    for t,r in traces.items():
        arrays.update({f"observation/{t}/{k}":v for k,v in r.items()})
    ranks=[r["V_proxy_nm3"] for r in manifest["TEM_rows"]]
    lam=np.linspace(490,600,550)
    lines=np.exp(-.5*((HC/lam[None,:]-cfg["photon"][:,None])/BASE["sigma_eV"])**2)*HC/lam**2
    arrays.update(cw_table=cw,temperature_grid=grid,first_cross_and_escape=kin,
                  first_cross_and_escape_10x=probe,group_counts=counts,rad_ratio=cfg["opt"],
                  photon_eV=cfg["photon"],wl_gap_eV=cfg["gap"],model_wavelength=lam,
                  model_initial_spectrum=(f*cfg["opt"])@lines,
                  figure_volume_boundaries=np.array([(ranks[k-1]+ranks[k])/2 for k in (10,20,30)]),
                  band_weights=band_weight(cfg,BASE),trpl_temperatures=sorted(traces))
    np.savez_compressed(OUT/"plot_data.npz",**arrays)
    summary={"model_settings":BASE,"band_nm":BANDS,"TEM_counts_10nm_5nm":counts.tolist(),
             "band_weights":band_weight(cfg,BASE).tolist(),"TEM_rows":manifest["TEM_rows"],
             "CWPL_source":cwm,"TRPL_source":archive["trpl"],"TRPL_archive_sha256":sha(PL0/"plot_data.npz"),
             "nextnano_levels_sha256":sha(LEVELS),"metrics":stats,"sensitivity":sens,
             "room_temperature_first_arrival":{"small_to_large":kin[0,-1,0],"large_to_small":kin[1,-1,0],
                "small_to_large_attempt_10x":probe[0,-1,0],"large_to_small_attempt_10x":probe[1,-1,0],
                "first_escape_small":kin[0,-1,1],"first_escape_large":kin[1,-1,1]},
             "holdout":"three folds of complete kinetic temperatures. Per-band affine readout nuisance on full held-out traces.",
             "CW_300K_counts_ratio_to_measured":{name:(full[m]["cw_counts"]/cw[:,-1])[-1] for m,name in enumerate(REGIMES)}}
    (OUT/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False,default=str)+"\n")
    print(json.dumps({"metrics":stats,"room_temperature_first_arrival":summary["room_temperature_first_arrival"]},indent=2))
if __name__=="__main__":
    main()
