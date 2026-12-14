"""Compare one emitting group, independent groups, and two groups sharing a WL."""

import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares

from tlab_analysis import escape_rates as rates

ROOT = Path(__file__).resolve().parents[1]
PREVIOUS = ROOT / "data_PL/output/2026-12-10_1541_two_state"
OUT = ROOT / "data_PL/output/2026-12-10_1541_qd2_wl"
BANDS = ((505., 525.), (545., 575.))
ALT_BANDS = ((505., 530.), (540., 575.))
MODELS = ("BW", "M0", "MW")
LABEL = {"BW": "One emitting group + WL", "M0": "Independent H and L",
         "MW": "H and L + shared WL"}
COLOR = {"BW": "#68737f", "M0": "#ae521b", "MW": "#18678b"}
LOG_RATE_BOUNDS = np.log([1/5000, 0.5])


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def exp_shape(rate, edges):
    delta = np.diff(edges)
    return np.exp(-rate*edges[:-1]) * (-np.expm1(-rate*delta)) / (rate*delta)


def unpack(x):
    dH, dL, b = np.exp(x[:3])
    escape = np.array([dH*x[3], dL*x[4]])
    capture = b*x[5]*np.array([x[6], 1-x[6]])
    removal = np.array([dH-escape[0], dL-escape[1], b-capture.sum()])
    initial = np.array([1., np.exp(x[7]), 0.])
    return escape, capture, removal, initial


def population(edges, escape, capture, removal, initial):
    generator, transfer, loss = rates.population_matrix(
        ("H", "L", "W"), dict(zip(("H", "L", "W"), removal)),
        {"H:W": escape[0], "L:W": escape[1], "W:H": capture[0], "W:L": capture[1]})
    pulse = rates.LinearResponse(generator).pulse(initial)
    integral = pulse(edges, integrated=True)
    avg = np.diff(integral, axis=0) / np.diff(edges)[:, None]
    return avg, pulse, transfer, loss


def band_shapes(kind, x, edges, overlap):
    if kind == "BW":
        slow, fraction, fast_increment = np.exp(x[0]), x[1], np.exp(x[2])
        curve = (1-fraction)*exp_shape(slow, edges) + fraction*exp_shape(
            slow+fast_increment, edges)
        return np.column_stack((curve, curve))
    if kind == "M0":
        shapes = np.column_stack([exp_shape(k, edges) for k in np.exp(x)])
    else:
        pop, _, _, _ = population(edges, *unpack(x))
        shapes = pop[:, :2] / unpack(x)[3][:2]
    return (1-overlap)*shapes + overlap*shapes[:, ::-1]


def fit_shape(kind, edges, y, train, overlap, seed=None):
    reference = y[train].mean(axis=0)
    scale = np.ptp(y[train], axis=0)
    if np.any(scale <= 0):
        raise ValueError("both bands need a positive signal range")
    z = (y-reference)/scale
    rate_lo, rate_hi = LOG_RATE_BOUNDS
    if kind == "BW":
        lower, upper = [rate_lo, 0., rate_lo], [rate_hi, 1., rate_hi]
        starts = [np.array([np.log(1/130), f, np.log(1/t)]) for f,t in ((.2,20),(.5,50))]
    elif kind == "M0":
        lower, upper = [rate_lo]*2, [rate_hi]*2
        starts = [np.log([1/80, 1/150])]
    else:
        lower = [rate_lo]*3 + [0.]*4 + [-3.]
        upper = [rate_hi]*3 + [.995,.995,.995,1.,3.]
        starts = [
            np.r_[np.log([1/80,1/150,1/35]), .3,.1,.35,.25,0.],
            np.r_[np.log([1/120,1/100,1/15]), .1,.55,.35,.8,0.],
            np.r_[np.log([1/55,1/130,1/100]), .7,.2,.6,.5,0.],
        ]
    if seed is not None:
        starts = [seed, starts[0]]

    def regression(x):
        shapes = band_shapes(kind, x, edges, overlap)
        train_shape = shapes[train]
        mu = train_shape.mean(axis=0)
        spread = train_shape-mu
        denominator = np.sum(spread**2, axis=0)
        gain = np.zeros(2)
        np.divide(np.sum(spread*z[train], axis=0), denominator, out=gain,
                  where=denominator > 1e-24)
        gain = np.maximum(gain,0)
        return gain*(shapes-mu), gain, mu

    solutions = [least_squares(lambda x: (regression(x)[0]-z)[train].ravel(),
                               start, bounds=(lower,upper), max_nfev=250)
                 for start in starts]
    best = min(solutions, key=lambda fit: fit.cost)
    normalized, gain, mu = regression(best.x)
    return normalized*scale+reference, best.x, {
        "values": best.x.tolist(), "converged": bool(best.success),
        "active_bounds": best.active_mask.tolist(),
        "optical_gain": (gain*scale).tolist(),
        "additive_offset": (reference-gain*mu*scale).tolist(),
    }


def evaluate(observed, predicted, use):
    obs = observed[use]
    error = obs-predicted[use]
    rmse = np.sqrt(np.mean(error**2, axis=0))
    scaled = rmse/np.ptp(obs,axis=0)
    return {"rmse": rmse.tolist(), "nrmse": scaled.tolist(),
            "combined": float(np.sqrt(np.mean(scaled**2)))}


def fit_comparison(edges, t, observed, overlap=0., cross_validate=True):
    train = np.ones(len(t),dtype=bool)
    cv_use = (t-t[0]) >= 20.
    fold_indices = np.array_split(np.flatnonzero(cv_use),5)
    split = np.full(len(t), -1)
    for i,index in enumerate(fold_indices):
        split[index] = i
    predictions, scores, params, folds = {}, {}, {}, {}
    for label in MODELS:
        prediction, x, info = fit_shape(label, edges, observed, train, overlap)
        scores[label] = {"fit": evaluate(observed,prediction,train)}
        predictions[label],params[label] = prediction,info
        if cross_validate:
            heldout = np.full_like(observed,np.nan)
            convergence = []
            for fold in fold_indices:
                learn = train.copy()
                learn[fold] = False
                # Refit each fold from fixed starts. Full-data rates would leak held-out bins.
                predicted, _, fold_info = fit_shape(label,edges,observed,learn,overlap)
                heldout[fold] = predicted[fold]
                convergence.append(fold_info["converged"])
            scores[label]["held_out"] = evaluate(observed,heldout,cv_use)
            scores[label]["heldout_fit_converged"] = convergence
            folds[label] = heldout
    return {"predictions": predictions, "scores": scores, "params": params,
            "heldout": folds, "split": split}


def rate_equivalence(edges, x):
    """Rescale hidden W and keep both H and L populations exactly invariant."""
    escape, capture, loss, initial = unpack(x)
    diag = loss[:2]+escape
    w_removal = loss[2]+capture.sum()
    lo = capture.sum()/w_removal
    hi = min((d/e for d,e in zip(diag,escape) if e>0), default=np.inf)
    scales = np.array([(lo+1)/2, (max(1.,min(hi,5.))+1)/2])
    flows, waves = [], []
    for scale in scales:
        ee, cc = scale*escape, capture/scale
        gg = np.r_[diag-ee, w_removal-cc.sum()]
        pred,pulse,transfer,removal = population(edges,ee,cc,gg,initial)
        expected_loss = (np.diff(pulse(edges[[0,-1]],integrated=True),axis=0)[0]
                         @ removal)
        np.testing.assert_allclose(pulse(edges[0]).sum()-pulse(edges[-1]).sum(),
                                   expected_loss, atol=1e-7)
        waves.append(pred)
        flows.append(np.r_[ee,cc,gg])
    np.testing.assert_allclose(waves[0][:,:2],waves[1][:,:2],atol=1e-6)
    return scales,np.asarray(waves),np.asarray(flows)


def bands_for(wavelength, image, ranges):
    masks = np.array([(wavelength>=lo)&(wavelength<=hi) for lo,hi in ranges])
    return masks, np.column_stack([image[:, m].sum(axis=1) for m in masks])


def save(fig,name):
    fig.savefig(OUT/"visualize"/name,dpi=155)
    plt.close(fig)


def plot(records):
    temperatures = list(records)
    fig, axes = plt.subplots(3,2,figsize=(11,9),layout="constrained")
    for row,t in enumerate((50,150,250)):
        record = records[t]
        for band,ax in enumerate(axes[row]):
            x = record["time_relative"]
            use = record["mask"]
            shown = (x >= -30) & (x <= 460)
            ax.plot(x[shown],record["full_observed"][shown,band],".",ms=2,color="#323e4b",
                    label="Measurement")
            for name in MODELS:
                ax.plot(x[use],record["predictions"][name][:,band],color=COLOR[name],
                        ls={"BW":"--","M0":":","MW":"-"}[name],label=LABEL[name])
            ax.axvspan(10,400,alpha=.06,color=COLOR["MW"])
            ax.set(xlim=(-30,460),ylabel="Background-corrected band signal (a.u.)",
                   xlabel="Time after overall PL maximum (ns)",
                   title=f"{t} K  |  {'Short' if band==0 else 'Long'}  {BANDS[band][0]:g}–{BANDS[band][1]:g} nm")
    axes[0,0].legend(fontsize=8)
    fig.suptitle("1541  |  Short- and long-wavelength TRPL on the same time axis")
    save(fig,"01_trpl_comparison.png")

    fig, axes = plt.subplots(2,2,figsize=(11,7),layout="constrained")
    for col,range_ in enumerate(("fit","held_out")):
        for band in range(2):
            ax=axes[band,col]
            for name in MODELS:
                score = [100*records[t]["scores"][name][range_]["nrmse"][band]
                         for t in temperatures]
                ax.plot(temperatures,score,"o-",ms=4,color=COLOR[name],label=LABEL[name])
            ax.set(xlabel="Temperature (K)",ylabel="RMSE / observed range (%)",
                   title=f"{'Short' if band==0 else 'Long'}  |  "
                   f"{'Fitted time points' if col==0 else 'Held-out time blocks'}")
    axes[0,0].legend(fontsize=8)
    fig.suptitle("1541  |  Prediction errors on the same observations")
    save(fig,"02_prediction_error.png")

    fig, axes = plt.subplots(2,2,figsize=(11,6.6),layout="constrained")
    for row,t in enumerate((15,300)):
        r=records[t]
        a,b=axes[row]
        mesh=a.pcolormesh(r["wave"],r["time_relative"],r["raw"],shading="auto")
        fig.colorbar(mesh,ax=a,label="Raw signal")
        for lo,hi in BANDS:
            a.axvline(lo,color="white",ls=":")
            a.axvline(hi,color="white",ls=":")
        a.axhline(10,color="white",ls="--")
        a.axhline(400,color="white",ls="--")
        a.set(xlabel="Wavelength (nm)",ylabel="Time after PL max. (ns)",title=f"{t} K  |  Raw image")
        b.plot(r["time_relative"],r["v"],color=COLOR["BW"],lw=.8)
        ref=r["reference"]
        b.plot(r["time_relative"][ref],r["v"][ref],"o",ms=3,color=COLOR["M0"],label="Reference rows")
        b.axhline(r["v"][ref].mean(),color=COLOR["M0"],ls="--",label="Mean reference")
        b.axvspan(10,400,alpha=.12,color=COLOR["MW"],label="Fit window")
        b.set(xlabel="Time after PL max. (ns)",ylabel="Sum over all 640 wavelength pixels",
              title="Scalar background from unfiltered wavelength sum")
        if row==0:
            b.legend(fontsize=8)
    save(fig,"03_data_and_windows.png")

    fig,ax=plt.subplots(figsize=(9,4),layout="constrained")
    pairs = [np.array(records[t]["independent_times_ns"]) for t in temperatures]
    ax.plot(temperatures,[p[0] for p in pairs],"o-",color=COLOR["MW"],label="Short band")
    ax.plot(temperatures,[p[1] for p in pairs],"s-",color=COLOR["M0"],label="Long band")
    ax.set(xlabel="Temperature (K)",ylabel="Apparent decay time (ns)",
           title="Independent single-exponential fits to the two bands")
    ax.legend()
    save(fig,"04_band_decay_times.png")


def plot_identifiability(summaries, arrays):
    fig, (a,b) = plt.subplots(1,2,figsize=(11,4),layout="constrained")
    temps=list(summaries)
    for band,marker,color in ((0,"o",COLOR["MW"]),(1,"s",COLOR["M0"])):
        differences=[]
        for t in temps:
            score=summaries[t]["model_scores"]
            differences.append(100*(score["BW"]["held_out"]["nrmse"][band]
                                    - score["MW"]["held_out"]["nrmse"][band]))
        a.plot(temps,differences,marker+"-",color=color,
               label="Short wavelength" if band==0 else "Long wavelength")
    a.axhline(0,color=COLOR["BW"],lw=1)
    a.set(xlabel="Temperature (K)",ylabel="BW error − MW error (percentage points)",
          title="A  Held-out improvement vs. two-state model")
    a.legend(fontsize=8)

    temp=15
    mask=arrays[f"{temp}/fit_mask"]
    time=arrays[f"{temp}/time_after_max_ns"][mask]
    population=arrays[f"{temp}/equivalent_model_populations"]
    rescaling=summaries[temp]["example_MW"]["hidden_population_rescaling"]
    for i,color in enumerate((COLOR["MW"],COLOR["M0"])):
        b.plot(time,population[i,:,2],color=color,label=f"WL scenario {i+1}  (scale {rescaling[i]:.2f})")
    b.set(xlabel="Time after overall PL maximum (ns)",ylabel="WL population (model units)",
          title=f"B  {temp} K  |  Same PL in both bands")
    b.legend(fontsize=8)
    save(fig,"05_recapture_identifiability.png")


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/"visualize").mkdir(exist_ok=True)
    previous_json=PREVIOUS/"summary.json"
    previous_npz=PREVIOUS/"plot_data.npz"
    metadata=json.loads(previous_json.read_text(encoding="utf-8"))
    arrays, records, summaries = {},{},{}
    with np.load(previous_npz,allow_pickle=False) as input_:
        for temp,source in metadata["trpl"].items():
            temp=int(temp)
            assert digest(ROOT/source["path"]) == source["sha256"]
            raw,corrected,time,wave,v,ref,mask,edges = (
                input_[f"TRPL/{temp}/{key}"] for key in
                ("raw","corrected","time","wave","v","ref","fit_rows","edges"))
            peak = source["peak_stored_ns"]
            assert np.array_equal(raw-source["scalar_background"],corrected)
            wl_masks,y = bands_for(wave,corrected,BANDS)
            alt_masks,alt = bands_for(wave,corrected,ALT_BANDS)
            relative=time-float(peak)
            obs=y[mask]
            edges=edges-edges[0]
            main_fit=fit_comparison(edges,relative[mask],obs)
            sensitivity={}
            for name,trace,overlap in (("15pct_cross_weight",obs,.15),("shifted_windows",alt[mask],0.)):
                sensitivity[name]=fit_comparison(edges,relative[mask],trace,overlap,
                                                 cross_validate=False)
            x=main_fit["params"]["MW"]["values"]
            ee,cc,gg,nn=unpack(x)
            scale,pop,rate_rows=rate_equivalence(edges,x)
            times_ns=np.exp(-np.array(main_fit["params"]["M0"]["values"])).tolist()
            records[temp]={**main_fit,"time_relative":relative,"mask":mask,"full_observed":y,
                           "wave":wave,"raw":raw,"v":v,"reference":ref,"independent_times_ns":times_ns}
            summaries[temp]={
                "source":source["path"],"source_sha256":source["sha256"],
                "scalar_background":source["scalar_background"],"V_reference_mean":source["V_reference_mean"],
                "background_count":int(ref.sum()),"absolute_peak_ns":float(peak),
                "wavelength_pixel_count":wl_masks.sum(1).tolist(),"time_row_count":int(mask.sum()),
                "short_long_apparent_times_ns":times_ns,"model_scores":main_fit["scores"],
                "parameters":main_fit["params"],"example_MW": {
                    "escape_HL_ns_inv":ee.tolist(),"capture_HL_ns_inv":cc.tolist(),
                    "removal_HLW_ns_inv":gg.tolist(),"initial_HLW":nn.tolist(),
                    "hidden_population_rescaling":scale.tolist()},
                "sensitivity_fit_scores":{n:v["scores"] for n,v in sensitivity.items()},
            }
            entries={"raw":raw,"corrected":corrected,"wavelength_nm":wave,"time_ns":time,
                     "time_after_max_ns":relative,"v_trace":v,"reference":ref,"fit_mask":mask,
                     "band_masks":wl_masks,"alt_band_masks":alt_masks,"observed":y,
                     "alt_observed":alt,"bin_edges_from_fit_start_ns":edges,
                     "cv_fold":main_fit["split"],"equivalent_model_populations":pop,
                     "equivalent_rate_rows_eH_eL_cH_cL_gH_gL_gW":rate_rows}
            for name in MODELS:
                entries[f"{name}_predicted"]=main_fit["predictions"][name]
                entries[f"{name}_heldout"]=main_fit["heldout"][name]
                for suffix,sens in sensitivity.items():
                    entries[f"{name}_{suffix}_predicted"]=sens["predictions"][name]
            arrays.update({f"{temp}/{key}":value for key,value in entries.items()})
            print(temp, {k:[round(100*s["fit"]["combined"],2),
                            round(100*s["held_out"]["combined"],2)]
                         for k,s in main_fit["scores"].items()},
                  "independent times",np.round(times_ns,1),flush=True)
    plot(records)
    plot_identifiability(summaries,arrays)
    np.savez_compressed(OUT/"plot_data.npz",**arrays)
    summary={
        "sample":"1541","source_activity":str(PREVIOUS.relative_to(ROOT)),
        "source_summary_sha256":digest(previous_json),"source_plot_data_sha256":digest(previous_npz),
        "bands_nm":BANDS,"sensitivity_bands_nm":ALT_BANDS,"temperature_results":summaries,
        "processing":{"baseline":"reused exact scalar 950–990 ns background; no second subtraction",
                      "time":"10–400 ns after all-wavelength PL maximum",
                      "excitation_and_IRF":"post-peak fit; time zero and IRF unverified",
                      "optical":"two fixed windows; pure-band proxy with 15% opposite-shape sensitivity",
                      "normalization":"active observed training range per band for objective; fitted nonnegative amplitude and real constant",
                      "smoothing":False,"clipping":False,"wavelength_density_conversion":False,
                      "energy_labels":"effective high/low optical energy populations, not a carrier-level ordering",
                      "initial_W":"zero at fit-window start as a conditional representation, not physical excitation time",
                      "fit":"temperature-by-temperature; five contiguous holdouts after the first 20 ns of retained data",
                      "rate_bounds_ns_inv":[1/5000, .5]},
    }
    (OUT/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False)+"\n",
                                   encoding="utf-8")


if __name__=="__main__":
    main()
