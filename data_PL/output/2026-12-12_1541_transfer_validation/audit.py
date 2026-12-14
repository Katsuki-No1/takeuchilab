"""Check conservation and show how model conclusions change across holdouts."""
import json

import numpy as np

from compare import (Comparison, CONTROLS, MODES, OLD, OUT, SHORT, COLORS,
                     KB, plt, evaluate, save)


def main():
    summary=json.loads((OUT/"summary.json").read_text())
    ctx=OLD["inputs"]()
    manifest, _, rows, counts, _, _, _, _, _=ctx
    with np.load(OUT/"plot_data.npz") as data:
        arrays={k:data[k] for k in data.files}
    energy=arrays["aligned_electron_eV"]
    b=arrays["matrix_barriers_eV"]
    kernel=arrays["direct_kernel"]
    comp=Comparison(ctx,energy,b.min(axis=1),kernel)
    # Detailed balance of the induced redistribution rates and sink accounting.
    checks=[]
    for m in MODES:
        for t in comp.temp:
            p=np.array(summary["results"][m]["fit"]["params"])
            s=summary["results"][m]["fit"]["strength"]
            a,gamma=comp.generator(t,p,m,s)
            nr=np.exp(p[1])+np.exp(p[2]-p[3]/(KB*t))
            wl, pw, ga, pg, direct = comp.coeff[t]
            transfer = {"No transfer":np.zeros((4,4)), "WL": s*.5*np.outer(pw,wl),
                        "GaN matrix": s*.5*np.outer(pg,ga), "Direct tunnel": s*direct}[m]
            weight=comp.f*np.exp(-(energy-energy.min())/(KB*t))
            flux=transfer*weight[None,:]
            np.testing.assert_allclose(flux,flux.T,rtol=1e-10,atol=1e-280)
            np.testing.assert_allclose(a.sum(axis=0)[:4],
                                       -gamma-nr-(.5*s*ga if m=="GaN matrix" else 0.),
                                       atol=1e-13)
            np.testing.assert_allclose(a.sum(axis=0)[4:],-.1,atol=1e-13)
            assert np.min(a-np.diag(a.diagonal()))>=0.
            p0=np.r_[comp.f,np.zeros(len(a)-4)]
            n_int=np.linalg.solve(-a,p0)
            assert np.min(n_int)>=-1e-12
            np.testing.assert_allclose(-(a.sum(axis=0)@n_int),1.,atol=1e-11)
            checks.append((m,int(t)))
    # Remove the projection pair responsible for most of the WKB proxy weight.
    strongest=max(summary["TEM_pairs"],key=lambda p:p["wkb_proxy"])
    i,j=np.asarray(strongest["bins"])-1
    fewer=kernel.copy()
    f=counts.sum(axis=0)
    fewer[i,j]-=strongest["wkb_proxy"]/f[j]
    fewer[j,i]-=strongest["wkb_proxy"]/f[i]
    assert np.min(fewer)>=-1e-18
    fewer=np.maximum(fewer,0.)
    if "exclude_dominant_TEM_pair" not in summary["sensitivities"]:
        sensitivity=evaluate(Comparison(ctx,energy,b.min(axis=1),fewer),
                             (MODES[0],MODES[-1]),[comp.temp[k::3] for k in range(3)])
        for m,r in sensitivity.items():
            for k,v in list(r.items()):
                if isinstance(v,np.ndarray):
                    arrays[f"exclude_dominant_TEM_pair/{m}/{k}"]=r.pop(k)
        summary["sensitivities"]["exclude_dominant_TEM_pair"]=sensitivity
        arrays["direct_kernel_excluding_dominant_pair"]=fewer
        np.savez_compressed(OUT/"plot_data.npz",**arrays)
    summary["audit"]=dict(conservation_and_detailed_balance=checks,
                          strongest_pair=strongest, strongest_WKB_proxy_fraction=strongest["wkb_proxy"]/
                          sum(p["wkb_proxy"] for p in summary["TEM_pairs"]))

    groups={"main":summary["results"],**summary["sensitivities"]}
    fig,ax=plt.subplots(2,2,figsize=(12,7),layout="constrained")
    results=summary["results"]
    for a,metric,unit in ((ax[0,0],"cw_rmse","CWPL relative RMSE"),
                          (ax[0,1],"tr_median","TRPL contrast median RMSE")):
        labels=["Interleaved","Temp. blocks","+57 meV optics","Lateral GaN only",
                "TEM Δz ≤ 1 nm","Drop closest pair"]
        points=np.arange(len(groups))
        for i,mode in enumerate(MODES[1:]):
            y=[100*(rs[mode]["hold_"+metric]-rs[MODES[0]]["hold_"+metric])
               if mode in rs else np.nan for rs in groups.values()]
            a.plot(points+.13*(i-1),y,"o",label=mode,color=COLORS[i+1])
        a.axhline(0,c=".55",lw=.8)
        a.set(title=unit,xlabel="Holdout or input sensitivity",ylabel="Change vs. no transfer (pp)",
              xticks=points,xticklabels=labels)
        a.tick_params(axis="x", labelrotation=17)
    ax[0,0].legend(frameon=False,fontsize=8)
    a=ax[1,0]
    for i,mode in enumerate(MODES[1:]+CONTROLS):
        error0=arrays["main/No transfer/hold_tr_rmse"]
        error=arrays[f"main/{mode}/hold_tr_rmse"]
        diffs=[100*np.median((error-error0)[np.isin(comp.tt,fold["held_K"])])
               for fold in results[mode]["folds"]]
        a.plot([i]*3,diffs,"o",color=COLORS[i+1])
        summary["audit"].setdefault("paired_fold_TRPL_change_pp",{})[mode]=diffs
    a.axhline(0,c=".55",lw=.8)
    a.set(title="Held-out TRPL: paired median by fold",ylabel="Change vs. no transfer (pp)",
          xticks=range(5),xticklabels=SHORT[1:])
    a=ax[1,1]
    base=results[MODES[0]]["fit"]["objective"]
    a.bar(np.arange(5),[100*(results[m]["fit"]["objective"]/base-1) for m in MODES[1:]+CONTROLS],
          color="#577c8b")
    a.axhline(0,c=".55",lw=.8)
    a.set(title="One additional parameter: route and non-route controls",
          ylabel="Full-fit joint loss change (%)",xticks=range(5),xticklabels=SHORT[1:])
    fig.suptitle("1541 · Sensitivity of model ranking and same-size controls")
    save(fig,"07_sensitivity")
    (OUT/"summary.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False,allow_nan=False)+"\n")
    print(f"Checked {len(checks)} model–temperature combinations")


if __name__=="__main__":
    main()
