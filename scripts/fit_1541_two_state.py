"""First two-state comparison using 1541 CWPL and the May 1-us TRPL series."""

from pathlib import Path
import hashlib
import json
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from openpyxl import load_workbook
from scipy.optimize import least_squares

from tlab_analysis import escape_rates as model
from tlab_analysis import trpl

ROOT = Path(__file__).resolve().parents[1]
CW = ROOT / "data_PL/2026/CWPL/AlGaN_temperature/1541_CWPL_Arrhenius_Summary_2026.xlsx"
TR = ROOT / "data_PL/2026/学会で使用するdata/2026.5.26(1541)/1541(温度依存性)"
OUT = ROOT / "data_PL/output/2026-12-10_1541_two_state"
WINDOW = (505., 575.)
SUB_BANDS = ((505., 525.), (525., 545.), (545., 575.))
START, END = 10., 400.
REFERENCE = (950., 990.)
BLUE, ORANGE, GREY = "#194e79", "#b6511a", "#6f7882"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cw_measurement():
    book = load_workbook(CW, read_only=True, data_only=True)
    try:
        sheet = book["1541_CWPL_Arrhenius_Summary_202"]
        assert "積分発光強度" in sheet["G16"].value
        rows = np.array([[sheet[f"{col}{i}"].value for col in "BDEFG"]
                         for i in range(17, 29)], dtype=float)
        literature = [sheet[f"B{i}"].value for i in (8, 9, 10, 11, 12)]
        return rows, {"path": str(CW.relative_to(ROOT)), "sha256": sha(CW),
                      "sheet": sheet.title, "rows": [17, 28], "columns": list("BDEFG"),
                      "excitation": sheet["B3"].value, "measurement_date": sheet["B4"].value,
                      "archived_arrhenius": literature}
    finally:
        book.close()


def cw_fit(temperature, counts):
    def predict(x, t):
        i0, q, energy = np.exp(x)
        return i0 / (1 + q*np.exp(-energy/(model.KB_EV_K*t)))

    fit = least_squares(lambda x: np.log(predict(x, temperature)/counts),
                        np.log([count_scale := counts.max(), 100, .04]),
                        bounds=(np.log([count_scale*.1, 1e-3, .0001]),
                                np.log([count_scale*100, 1e7, .4])))
    assert fit.success
    estimates = np.exp(fit.x)
    i0, q, energy = estimates
    # Example gauges: the two-state steady-state solution is exact for
    # gamma_B=gamma_W=1 in arbitrary units, c as shown, and G_W=0.
    y = predict(fit.x, temperature)
    checks = []
    for capture in (0., 4.):
        curve = []
        for t in temperature:
            escape = model.thermal_rate(q*(1+capture), energy, t)
            generator, _, _ = model.population_matrix(
                ("B", "W"), {"B": 1., "W": 1.}, {"B:W": escape, "W:B": capture})
            curve.append(model.LinearResponse(generator).steady([i0, 0])[0])
        np.testing.assert_allclose(curve, y)
        checks.append({"relative_capture": capture, "escape_prefactor": q*(1+capture)})
    return y, predict(fit.x, np.linspace(25, 300, 400)), {
        "I0": i0, "Q": q, "E_effective_meV": energy*1000,
        "log_RMSE": float(np.sqrt(np.mean(np.log(y/counts)**2))),
        "relative_RMSE": float(np.sqrt(np.mean((y/counts-1)**2))),
        "max_relative_residual": float(np.max(abs(y/counts-1))),
        "example_rate_gauges": checks,
    }


def load_trace(path):
    data = trpl.read_file(path)
    time = np.sort(data.time.unique()) * 1000.
    wave = np.sort(data.wavelength.unique()) * 4.
    raw = data.to_streak_image()
    v = raw.sum(axis=1)
    ref = (time >= REFERENCE[0]) & (time <= REFERENCE[1])
    assert len(time) == 480 and time[-1] > 990 and ref.sum() >= 10
    assert "Time=1 us" in data.metadata[1]
    bg = v[ref].mean() / len(wave)
    corrected = raw - bg
    peak_index = int(v.argmax())
    peak = time[peak_index]
    band = (wave >= WINDOW[0]) & (wave <= WINDOW[1])
    rows = (time >= peak+START) & (time <= peak+END)
    y = corrected[:, band].sum(axis=1)
    sub_masks = np.array([(wave >= lo) & (wave < hi if j<2 else wave <= hi)
                          for j, (lo, hi) in enumerate(SUB_BANDS)])
    subs = np.array([corrected[:, m].sum(axis=1) for m in sub_masks])
    return dict(time=time, wave=wave, raw=raw, corrected=corrected, v=v, ref=ref,
                bg=bg, peak=peak, peak_index=peak_index, band=band, fit_rows=rows,
                trace=y, sub_masks=sub_masks, sub_traces=subs, metadata=data.metadata)


def average_exponential(rate, edges, origin):
    widths = np.diff(edges)
    return np.exp(-rate*(edges[:-1]-origin))*(-np.expm1(-rate*widths))/(rate*widths)


def fit_decay(edges, y, two, use=None):
    """Fit positive amplitudes and a constant nuisance offset to bin means."""
    if use is None:
        use = np.ones(len(y), dtype=bool)
    scale = float(np.ptp(y[use]))
    if scale <= 0:
        raise ValueError("intensity range has to be positive")
    origin = edges[0]
    normalized = y/scale
    offset = float(np.median(normalized[use][-8:]))
    lower = [-np.inf, 0., np.log(1/5000)]
    upper = [np.inf, np.inf, np.log(1/4)]
    starts = [[offset, 1., np.log(1/110)]]
    if two:
        lower += [0., np.log(1/5000)]
        upper += [np.inf, np.log(1/4)]
        starts = [[offset, .7, np.log(1/s), .3, np.log(1/f)]
                  for s,f in ((70,15), (250,35), (450,6))]

    def parts(x):
        bkg, aslow, log_slow = x[:3]
        slow = np.exp(log_slow)
        f = aslow * average_exponential(slow, edges, origin)
        if two:
            f += x[3] * average_exponential(slow + np.exp(x[4]), edges, origin)
        return f+bkg

    candidates = [least_squares(lambda x: (parts(x)-normalized)[use], x,
                                bounds=(lower, upper), max_nfev=800)
                  for x in starts]
    result = min(candidates, key=lambda z: z.cost)
    bkg, aslow, log_slow = result.x[:3]
    describe = {"offset": bkg*scale, "amp_slow": aslow*scale, "slow_ns_inv": np.exp(log_slow),
                "success": bool(result.success), "boundary": result.active_mask.tolist()}
    if two:
        describe.update(amp_fast=result.x[3]*scale,
                        fast_ns_inv=np.exp(log_slow)+np.exp(result.x[4]))
    return parts(result.x)*scale, describe


def two_state_scenarios(edges, estimates, count=101):
    """Share trace/determinant and modal coefficients while varying escape/capture."""
    slow, fast = estimates["slow_ns_inv"], estimates["fast_ns_inv"]
    ab, af = estimates["amp_slow"], estimates["amp_fast"]
    total = ab + af
    a = (ab*slow + af*fast)/total
    b = slow+fast-a
    product = (slow+fast-a)*a - slow*fast
    if product <= 0 or min(ab, af) <= 0:
        return None, None
    escapes = np.linspace(product/b, a, count)
    detail = np.column_stack((escapes, product/escapes, a-escapes, b-product/escapes))
    expected = None
    equilibrium = []
    for e,c,gB,gW in detail[[0, count//2, -1]]:
        generator, _, _ = model.population_matrix(
            ("B", "W"), {"B": max(0, gB), "W": max(0, gW)}, {"B:W": e, "W:B": c})
        response = model.LinearResponse(generator)
        n = response.pulse([total, 0])
        predicted = np.diff(n(edges-edges[0], integrated=True), axis=0) / np.diff(edges)[:, None]
        if expected is None:
            expected = predicted[:, 0]
        np.testing.assert_allclose(predicted[:, 0], expected, rtol=1e-9, atol=1e-7)
        equilibrium.append(predicted)
    return detail, np.array(equilibrium)


def score(x, y):
    rms = np.sqrt(np.mean((x-y)**2))
    return {"RMSE": float(rms), "NRMSE_by_observed_range": float(rms/np.ptp(y)),
            "R2": float(1-np.sum((x-y)**2)/np.sum((y-y.mean())**2))}


def analyze_case(data):
    t, mask, y = data["time"], data["fit_rows"], data["trace"]
    indices = np.flatnonzero(mask)
    edges = model.bin_edges(t)[indices[0]:indices[-1]+2]
    observed = y[mask]
    one, k1 = fit_decay(edges, observed, False)
    two, k2 = fit_decay(edges, observed, True)
    scenarios, populations = two_state_scenarios(edges, k2)
    if populations is not None:
        np.testing.assert_allclose(populations[1, :, 0]+k2["offset"], two, atol=1e-6)
    # Keep the first 20 ns of the retained window in training so folds
    # evaluate decay interpolation/forecast, rather than reconstruct an
    # unobserved leading fast mode by backward exponential extrapolation.
    assess = np.flatnonzero((t[mask] - t[mask][0]) >= 20.)
    folds = np.array_split(assess, 5)
    cv = np.full((2, len(observed)), np.nan)
    cv_groups = np.full(len(observed), -1, dtype=int)
    for fold, test in enumerate(folds):
        train = ~np.isin(np.arange(len(observed)), test)
        cv_groups[test] = fold
        for j in range(2):
            prediction, _ = fit_decay(edges, observed, bool(j), train)
            cv[j, test] = prediction[test]
    sensitivity = {}
    for start,end in ((5, 400), (20, 400), (10, 350), (10, 450)):
        ix = np.flatnonzero((t >= data["peak"]+start) & (t <= data["peak"]+end))
        control_edges = model.bin_edges(t)[ix[0]:ix[-1]+2]
        predictions = [fit_decay(control_edges, y[ix], two) for two in (False, True)]
        sensitivity[f"{start}–{end}"] = [
            {"parameters": p, "score": score(trace, y[ix])} for trace,p in predictions]
    sub_fitted = []
    for sub in data["sub_traces"]:
        design = np.column_stack((two-k2["offset"], np.ones(len(two))))
        coef = np.linalg.lstsq(design, sub[mask], rcond=None)[0]
        if coef[0] < 0:
            coef = [0., sub[mask].mean()]
        sub_fitted.append(design@coef)
    return {
        "edges": edges, "one": one, "two": two, "heldout_predict": cv, "heldout_fold": cv_groups,
        "scenarios": scenarios, "populations": populations, "sub_fitted": np.array(sub_fitted),
        "summary": {"single": k1, "two_mode": k2, "single_score": score(one, observed),
                    "two_score": score(two, observed),
                    "blocked_CV": [score(p[assess], observed[assess]) for p in cv],
                    "fit_actual_ns": [float(t[mask][0]), float(t[mask][-1])],
                    "fit_rows": int(mask.sum()), "wavelength_pixels": int(data["band"].sum()),
                    "sensitivity": sensitivity,
                    "sub_band_shared_shape_RMSE": [
                        score(p, sub[mask])["RMSE"] for p,sub in zip(sub_fitted,data["sub_traces"])]}
    }


def check_shared_rates(records, cw_stats):
    """Conditionally impose the CW temperature law on all TRPL temperatures."""
    activation = cw_stats["E_effective_meV"]/1000
    q = cw_stats["Q"]

    def predict(x):
        gB, b = np.exp(x[:2])
        retained = x[2]
        output = []
        for temperature, (data, result) in records.items():
            e = model.thermal_rate(q*gB/(1-retained), activation, temperature)
            generator, _, _ = model.population_matrix(
                ("B", "W"), {"B": gB, "W": b*(1-retained)},
                {"B:W": e, "W:B": b*retained})
            edges = result["edges"]
            pulse = model.LinearResponse(generator).pulse([1., 0.])
            basis = np.diff(pulse(edges-edges[0], integrated=True), axis=0)[:, 0]/np.diff(edges)
            y = data["trace"][data["fit_rows"]]
            design = np.column_stack((basis, np.ones(len(basis))))
            coef = np.linalg.lstsq(design, y, rcond=None)[0]
            if coef[0] < 0:
                coef = np.array([0., y.mean()])
            y_pred = design @ coef
            output.append((temperature, y_pred, y, e, coef))
        return output

    def residual(x):
        return np.concatenate([(prediction-y)/np.ptp(y) for _,prediction,y,_,_ in predict(x)])

    bounds = (np.r_[np.log([1/5000, 1/5000]), 0.],
              np.r_[np.log([1., 1.]), .995])
    fits = [least_squares(residual, np.r_[np.log([gB,b]), f], bounds=bounds)
            for gB,b,f in ((.006,.06,.4), (.008,.02,.8), (.02,.15,.1))]
    fit = min(fits, key=lambda f: f.cost)
    gB,b = np.exp(fit.x[:2])
    p = fit.x[2]
    stats = {"gamma_B_ns_inv": gB, "capture_ns_inv": b*p, "gamma_W_ns_inv": b*(1-p),
             "return_branch_probability": p, "success": bool(fit.success),
             "bounds_active": fit.active_mask.tolist(), "temperature_scores": {}}
    for t, y_pred, y, e, coef in predict(fit.x):
        records[t][1]["cw_constrained_prediction"] = y_pred
        stats["temperature_scores"][t] = {
            **score(y_pred, y), "escape_ns_inv": e, "amplitude": coef[0], "offset": coef[1]}
    return stats


def save_fig(fig, name):
    fig.savefig(OUT/"visualize"/name, dpi=155)
    plt.close(fig)


def plot_all(rows, cw, curve, stats, records):
    temperature = rows[:, 0]
    counts = rows[:, -1]
    fig, ax = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    a,b,c,d = ax.ravel()
    a.semilogy(temperature, counts/counts[0], "o", c=BLUE, label="CWPL measurement")
    a.semilogy(np.linspace(25,300,400), curve/counts[0], color=ORANGE,
               label=f"Two-state steady response (effective Ea = {stats['E_effective_meV']:.1f} meV)")
    a.legend(fontsize=9)
    a.set(xlabel="Temperature (K)", ylabel="CWPL integrated intensity / measured 25 K",
          title="A  Thermal quenching")
    b.axhline(0, color=GREY, lw=1)
    b.plot(temperature, 100*(cw/counts-1), "o-", c=ORANGE)
    b.set(xlabel="Temperature (K)", ylabel="(Model − data) / data (%)",
          title="B  CWPL residual")
    temps = list(records)
    for idx,label,cx in ((0,"Single exponential",GREY),(1,"Two-state equivalent",BLUE)):
        key = ("single_score","two_score")[idx]
        c.plot(temps, [100*records[t][1]["summary"][key]["NRMSE_by_observed_range"] for t in temps],
               ".-", color=cx, label=label)
        d.plot(temps, [100*records[t][1]["summary"]["blocked_CV"][idx]["NRMSE_by_observed_range"]
                       for t in temps], ".-", color=cx, label=label)
    c.plot(temps, [100*score(records[t][1]["cw_constrained_prediction"],
                            records[t][0]["trace"][records[t][0]["fit_rows"]])[
                                "NRMSE_by_observed_range"] for t in temps],
           "x--", color=ORANGE, label="Common rates constrained by CWPL")
    for axis,title in ((c,"C  TRPL fit"),(d,"D  Held-out time blocks (early data retained)")):
        axis.set(xlabel="Temperature (K)", ylabel="RMSE / observed range (%)", title=title)
        axis.legend(fontsize=9)
    fig.suptitle("1541  |  CWPL and TRPL compared under their own measurement conditions")
    save_fig(fig, "01_agreement.png")

    fig, axes = plt.subplots(4, 3, figsize=(12, 10), layout="constrained")
    for j,(temp,(data,res)) in enumerate(records.items()):
        axis = axes.ravel()[j]
        mask = data["fit_rows"]
        xx = data["time"]-data["peak"]
        axis.plot(xx, data["trace"], ".", ms=1.8, color=GREY, label="Measured")
        axis.plot(xx[mask], res["one"], color=ORANGE, ls="--", label="Single exp.")
        axis.plot(xx[mask], res["two"], color=BLUE, label="B ↔ W equivalent")
        axis.plot(xx[mask], res["cw_constrained_prediction"], color="#7251a0",
                  ls=":", label="CWPL-constrained")
        axis.set(xlim=(-25, 460), title=f"{temp} K", xlabel="Time after PL maximum (ns)",
                 ylabel="Band signal (a.u.)")
        axis.axvspan(START,END,alpha=.05,color=BLUE)
    for axis in axes.ravel()[len(records):]:
        axis.axis("off")
    axes[0,0].legend(fontsize=8)
    fig.suptitle("1541 TRPL  |  505–575 nm  |  Fit starts 10 ns after the PL maximum")
    save_fig(fig, "02_trpl_curves.png")

    fig, axes = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
    for (temp,(data,res)), (a,b,c) in zip([(15,records[15]), (300,records[300])], axes):
        wave,time = data["wave"],data["time"]
        mesh = a.pcolormesh(wave,time,data["raw"],shading="auto",cmap="viridis")
        fig.colorbar(mesh,ax=a,label="Raw signal")
        for w in WINDOW:
            a.axvline(w,color="white",ls=":")
        for t in res["summary"]["fit_actual_ns"]:
            a.axhline(t,color="white",ls="--")
        a.set(title=f"{temp} K  |  Raw streak", xlabel="Wavelength (nm)", ylabel="Stored sweep (ns)")
        b.plot(time,data["v"],color=BLUE,lw=.8)
        b.plot(time[data["ref"]],data["v"][data["ref"]],".",color=ORANGE,ms=4)
        b.axhline(data["bg"]*len(wave),color=ORANGE,ls="--")
        b.axvspan(time[data["fit_rows"]][0],time[data["fit_rows"]][-1],alpha=.13,color=BLUE)
        b.set(title="All wavelengths and scalar reference",xlabel="Stored sweep (ns)",
              ylabel="Raw sum (a.u.)")
        for k,((lo,hi), trace) in enumerate(zip(SUB_BANDS,data["sub_traces"])):
            m=data["fit_rows"]
            line,=c.plot(time[m]-data["peak"], trace[m],".",ms=2,label=f"{lo:g}–{hi:g} nm")
            c.plot(time[m]-data["peak"],res["sub_fitted"][k],color=line.get_color())
        c.set(title="Sub-bands with one shared time shape",xlabel="Time after PL maximum (ns)",
              ylabel="Band signal (a.u.)")
        c.legend(fontsize=7)
    save_fig(fig,"03_processing_and_bands.png")

    temp = 100
    data,res = records[temp]
    if res["scenarios"] is None:
        temp = next(t for t,(_, r) in records.items() if r["scenarios"] is not None)
        data,res = records[temp]
    fig, axes = plt.subplots(1,3,figsize=(13,4),layout="constrained")
    m = data["fit_rows"]
    times = data["time"][m]-data["peak"]
    s,p = res["scenarios"],res["populations"]
    left,middle,right = axes
    left.plot(times,data["trace"][m],".",ms=2,color=GREY,label="Measured")
    for pos,color,label in ((0,ORANGE,"Strong return"),(2,BLUE,"Weaker return")):
        left.plot(times,p[pos,:,0]+res["summary"]["two_mode"]["offset"],color=color,
                  ls="--" if pos == 0 else ":",lw=2,label=label)
        middle.plot(times,p[pos,:,1]/p[pos,0,0],color=color,label=label)
    left.set(title=f"{temp} K  |  Identical predicted PL", xlabel="After PL maximum (ns)",
             ylabel="Band signal (a.u.)")
    middle.set(title="Different WL populations", xlabel="After PL maximum (ns)",
               ylabel="W / B at first observed bin")
    right.plot(s[:,0]*1e3,s[:,1]*1e3,color=BLUE)
    for pos,color in ((0,ORANGE),(-1,BLUE)):
        right.plot(s[pos,0]*1e3,s[pos,1]*1e3,"o",color=color)
    right.set(title="Equal fit along the full curve",xlabel="Escape rate (µs⁻¹)",
              ylabel="Recapture rate (µs⁻¹)")
    left.legend(fontsize=8)
    middle.legend(fontsize=8)
    save_fig(fig,"04_escape_recapture.png")
    return temp


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/"visualize").mkdir(exist_ok=True)
    rows,cw_meta = cw_measurement()
    cw, curve, cw_stats = cw_fit(rows[:,0], rows[:,-1])
    records, meta, arrays = {}, {}, {"cw_table": rows, "cw_prediction": cw,
                                     "cw_grid_temperature": np.linspace(25,300,400), "cw_curve": curve}
    files = sorted(TR.glob("1541_*K_*.img"),
                   key=lambda p: int(re.search(r"1541_(\d+)K",p.name)[1]))
    for file in files:
        temperature = int(re.search(r"1541_(\d+)K",file.name)[1])
        trace = load_trace(file)
        outcome = analyze_case(trace)
        assert temperature not in records
        records[temperature] = (trace,outcome)
        meta[temperature] = {**outcome["summary"], "path": str(file.relative_to(ROOT)),
                             "sha256": sha(file), "metadata": trace["metadata"],
                             "scalar_background": trace["bg"],
                             "V_reference_mean": trace["bg"]*len(trace["wave"]),
                             "reference_rows": int(trace["ref"].sum()),
                             "peak_stored_ns": trace["peak"],
                             "ref_tail_band_offset": float(trace["trace"][trace["ref"]].mean())}
        for key,value in {**trace,**outcome}.items():
            if isinstance(value,np.ndarray):
                arrays[f"TRPL/{temperature}/{key}"] = value
    shared = check_shared_rates(records,cw_stats)
    for temperature,(_,r) in records.items():
        arrays[f"TRPL/{temperature}/cw_constrained_prediction"] = r["cw_constrained_prediction"]
    representative = plot_all(rows,cw,curve,cw_stats,records)
    fig_note = "Each two-mode fit is mapped to an exact two-state transient with W=0 at the fitting window's first bin edge; mode amplitudes do not identify mechanism."
    summary = {"cwpl": {"source": cw_meta, "fit": cw_stats}, "trpl": meta,
               "conditional_CW_TRPL_shared_rates": shared,
               "observation": {"TRPL_time_scale": 1000, "TRPL_wavelength_scale": 4,
                               "band_nm": WINDOW, "sub_bands_nm": SUB_BANDS,
                               "fit_after_emission_max_ns": [START,END],
                               "reference_ns": REFERENCE, "clipping": False,
                               "smoothing": False, "weighting": "unweighted in each TRPL trace",
                               "CW_weighting": "unweighted in log intensity",
                               "IRF": "unavailable; post-peak comparison only",
                               "time_zero": "emission maximum display origin, not trigger",
                               "optics": "time-independent empirical band response; no Airy fit",
                               "tail_offset": "fitted constant after scalar background",
                               "CW_and_TRPL_fit": "separate primary fits due to excitation and unverified cross-calibration; conditional sensitivity imposes CW Q and Ea on all TRPL temperatures, W=0 at first fit bin edge, free detection amplitude and offset per trace, residuals weighted by inverse observed range",
                               "TRPL_CV": "Five contiguous holdouts of the retained bins after the first 20 ns; early bins always used; fit each fold with the same bounds. Normalize held-out RMSE by held-out observed range.",
                               "sub_band_response": "same temporal shape with nonnegative scale and constant offset"},
               "identifiability_figure_K": representative, "identifiability_note": fig_note}
    np.savez_compressed(OUT/"plot_data.npz",**arrays)
    (OUT/"summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False)+"\n",
                                    encoding="utf-8")
    print(json.dumps(cw_stats,indent=2))
    for t, result in meta.items():
        print(t, result["single_score"], result["two_score"],
              [item["NRMSE_by_observed_range"] for item in result["blocked_CV"]])


if __name__ == "__main__":
    main()
