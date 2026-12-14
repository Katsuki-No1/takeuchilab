"""1537 10 K: one raw-spectrum resonance, transparent single-exponential check.
Run from canonical workspace: .venv/bin/python data_PL/output/2026-11-04_1537_TRPL_single_resonance/analyze.py
Source files are read only; only this activity directory is written.
"""
from pathlib import Path
import hashlib
import json
import platform
import sys
import numpy as np
import pandas as pd
import scipy
from scipy.optimize import curve_fit
from scipy.signal import find_peaks, savgol_filter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path('/home/clann/takeuchilab')
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))
from tlab_analysis import trpl

SOURCE = ROOT / 'data_PL/2026/学会で使用するdata/2026.5.15(1537温度依存性本測定）/1537/1537_10K_Trigger0.5mW_sample1mW_1us_slit100um_10000frames_420LPF_grating500nm_center125nm_gain10_49counts.img'
REFERENCE_URL = 'https://www.degruyterbrill.com/document/doi/10.1515/pac-2013-0912/html'


def exponential(x, amplitude, tau, baseline):
    return amplitude * np.exp(-x / tau) + baseline


def fit_trace(t, y, valid, start, end, tail_mean, fixed_baseline=None):
    mask = valid & (t >= start) & (t <= end)
    x, yy = t[mask], y[mask]
    p0 = [max(float(yy.max() - tail_mean), 1.), 100., tail_mean]
    if fixed_baseline is None:
        p, cov = curve_fit(exponential, x, yy, p0=p0,
                           bounds=([0., .1, 0.], [np.inf, 10000., np.inf]),
                           maxfev=20000)
        parameters = 3
    else:
        pp, cc = curve_fit(lambda xx, aa, tt: exponential(xx, aa, tt, fixed_baseline),
                           x, yy, p0=p0[:2], bounds=([0., .1], [np.inf, 10000.]),
                           maxfev=20000)
        p = np.r_[pp, fixed_baseline]
        cov = np.zeros((3, 3)); cov[:2, :2] = cc
        parameters = 2
    pred = exponential(t, *p)
    res = y - pred
    rr = res[mask]
    result = dict(start_requested_ns=start, end_requested_ns=end,
                  start_actual_ns=float(x[0]), end_actual_ns=float(x[-1]),
                  n=int(mask.sum()), amplitude_counts=float(p[0]), tau_ns=float(p[1]),
                  baseline_counts=float(p[2]), tau_conditional_se_ns=float(np.sqrt(cov[1, 1])),
                  rmse_counts=float(np.sqrt(np.mean(rr**2))),
                  r_squared=float(1 - np.sum(rr**2) / np.sum((yy-yy.mean())**2)),
                  poisson_reduced_chi_square_diagnostic=float(np.sum(rr**2 / pred[mask]) / (mask.sum()-parameters)),
                  residual_lag1=float(np.corrcoef(rr[:-1], rr[1:])[0, 1]),
                  baseline_mode='free' if fixed_baseline is None else 'fixed_to_tail_mean')
    return result, mask, pred, res, cov


def main():
    vis = OUT / 'visualize'; vis.mkdir(parents=True, exist_ok=True)
    data = trpl.read_file(SOURCE)
    # The reader keeps axes in the file's stored units. Prior repository analyses
    # use x4 for the wavelength axis; metadata say us for this acquisition.
    t_stored = data.time.unique().astype(float)
    w_stored = data.wavelength.unique().astype(float)
    t = t_stored * 1000.
    w = w_stored * 4.
    raw = data.to_streak_image().astype(float)
    assert raw.shape == (len(t), len(w)) == (480, 640)
    assert np.all(np.diff(t) > 0) and np.all(np.diff(w) > 0)
    assert np.all(np.isfinite(raw)) and 'Time=1 us' in data.metadata[1]
    v = raw.sum(axis=1)
    edge = (v == 0)
    valid = (~edge) & (t <= 990.)
    global_peak_index = int(np.argmax(np.where(valid, v, -np.inf)))
    spectrum_mask = valid & (t >= t[global_peak_index])
    spectrum = raw[spectrum_mask].sum(axis=0)
    # Only feature selection is smoothed. Neither the extracted time trace nor
    # the fit data are smoothed, averaged, thresholded, clipped or normalized.
    smoothed = savgol_filter(spectrum, window_length=9, polyorder=2, mode='interp')
    prominence = .05 * np.ptp(smoothed)
    peaks, properties = find_peaks(smoothed, prominence=prominence, distance=10)
    peak = int(peaks[np.argmax(smoothed[peaks])])
    rank = list(peaks).index(peak)
    assert 0 < rank < len(peaks)-1
    left = int(peaks[rank-1] + np.argmin(smoothed[peaks[rank-1]:peak+1]))
    right = int(peak + np.argmin(smoothed[peak:peaks[rank+1]+1]))
    band = (np.arange(len(w)) >= left) & (np.arange(len(w)) <= right)
    y = raw[:, band].sum(axis=1)
    peak_index = int(np.argmax(np.where(valid, y, -np.inf)))
    dt = t - t[peak_index]
    tail = valid & (t >= 950.) & (t <= 990.)
    pre = valid & (dt >= -150.) & (dt <= -50.)
    tail_mean, tail_sd = float(y[tail].mean()), float(y[tail].std(ddof=1))
    intervals = [(0., 500.), (5., 500.), (10., 500.), (20., 500.),
                 (50., 500.), (100., 500.), (10., 200.), (10., 300.)]
    fits, arrays, covariances = [], {}, []
    for start, end in intervals:
        result, mask, prediction, residual, cov = fit_trace(dt, y, valid, start, end, tail_mean)
        label = f'free_{start:g}_{end:g}'
        result['fit_id'] = label; fits.append(result); covariances.append(cov)
        arrays[label+'_mask'] = mask
        arrays[label+'_prediction'] = prediction
        arrays[label+'_residual'] = residual
    fixed, fm, fp, fr, fc = fit_trace(dt, y, valid, 10., 500., tail_mean, tail_mean)
    fixed['fit_id'] = 'fixed_tail_10_500'; fits.append(fixed); covariances.append(fc)
    arrays['fixed_tail_10_500_mask'] = fm
    arrays['fixed_tail_10_500_prediction'] = fp
    arrays['fixed_tail_10_500_residual'] = fr
    primary = next(f for f in fits if f['fit_id'] == 'free_10_500')
    whole = fits[0]
    prediction = arrays['free_10_500_prediction']
    residual = arrays['free_10_500_residual']
    fitmask = arrays['free_10_500_mask']
    corrected_for_log = y - primary['baseline_counts']
    log_visible = valid & (corrected_for_log > 0.)
    # Residual block means are a visual diagnostic, never fit inputs.
    blocks = []
    for a, b in [(0., 10.)] + [(float(a), float(a+20)) for a in range(10, 490, 20)] + [(490., 500.)]:
        m = valid & (dt >= a) & (dt < b if b != 500 else dt <= b)
        if not m.any(): continue
        blocks.append(dict(start_ns=a, end_ns=b, mean_t_ns=float(dt[m].mean()),
                           n=int(m.sum()), mean_residual_counts=float(residual[m].mean()),
                           standard_error_from_tail_sd=tail_sd / np.sqrt(m.sum())))
    blocks_df = pd.DataFrame(blocks)
    metadata = dict(
        analysis_date_jst='2026-11-04', sample='1537', temperature_K=10,
        excitation_power='1 mW (filename)', frame_count=10000,
        source_file=str(SOURCE), source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        source_metadata=data.metadata,
        measurement_date_status='Unverified: directory says 2026.5.15, embedded Date says 2011/09/19. Analysis date is not measurement date.',
        source_selection_reason='10 K full raw image from the previously used conference/temperature-dependence directory; no pooling of repeats, powers or temperatures.',
        raw_image_shape=list(raw.shape), wavelength_scale_to_nm=4., time_scale_to_ns=1000.,
        axis_note='x4 wavelength convention inherited from repository TRPL analyses; not a new absolute wavelength calibration. Time unit us confirmed in header.',
        wavelength_spacing_median_nm=float(np.median(np.diff(w))),
        time_spacing_median_ns=float(np.median(np.diff(t))),
        global_peak_time_ns=float(t[global_peak_index]), band_peak_time_ns=float(t[peak_index]),
        analysis_endpoint_requested_ns=990., analysis_endpoint_actual_ns=float(t[valid][-1]),
        excluded_zero_sum_row_indices=np.flatnonzero(edge).tolist(),
        excluded_zero_sum_row_times_ns=t[edge].tolist(),
        excluded_nonzero_rows_after_990_ns=np.flatnonzero((~edge)&(t>990)).tolist(),
        spectrum_time_bounds_ns=[float(t[spectrum_mask][0]),float(t[spectrum_mask][-1])],
        spectrum_time_pixels=int(spectrum_mask.sum()),
        spectrum_rule='Raw pixel-count sum over time, peak through 990 ns inclusive; no background subtraction or delta-t weights.',
        selection_smoothing=dict(method='Savitzky-Golay', window_pixels=9, polynomial_order=2, mode='interp', approximate_window_span_nm=float(w[8]-w[0]), scope='Spectrum feature detection only'),
        peak_detection=dict(prominence_counts=float(prominence), distance_pixels=10,
                            rule='Largest smoothed peak; minima between it and its nearest prominent neighbors'),
        detected_peak_indices=peaks.tolist(), detected_peak_wavelengths_nm=w[peaks].tolist(),
        detected_peak_prominences=properties['prominences'].tolist(),
        selected_peak_index=peak, selected_peak_wavelength_nm=float(w[peak]),
        band_inclusive_indices=[left,right], band_inclusive_wavelength_centers_nm=[float(w[left]),float(w[right])],
        band_center_span_nm=float(w[right]-w[left]), band_wavelength_pixels=int(band.sum()),
        trace_rule='Sum all selected wavelength pixels per time row, inclusive of both valley center pixels; no delta-lambda weights.',
        corrections_before_fit='None: fit the uncorrected raw band sum.',
        model='I(dt)=A*exp(-dt/tau)+C; dt relative to raw band maximum; unweighted nonlinear least squares in linear count space; A>=0, 0.1<=tau<=10000 ns, C>=0.',
        initial_guess_rule='A=max(max(y_fit)-tail_mean,1), tau=100 ns, C=tail_mean',
        primary_fit_id='free_10_500',
        early_exclusion_note='10 ns is an exploratory cutoff motivated by the observed prompt deviation, not a measured IRF duration; 0/5/20/50/100 ns cutoff sensitivity retained.',
        background='C freely fitted in primary analysis. 950-990 ns band mean only a reference and sensitivity test; not a known zero-signal measurement.',
        tail_time_bounds_ns=[float(t[tail][0]),float(t[tail][-1])], tail_points=int(tail.sum()),
        tail_mean_counts=tail_mean, tail_sd_counts=tail_sd,
        pre_time_bounds_ns=[float(t[pre][0]),float(t[pre][-1])], pre_points=int(pre.sum()),
        pre_mean_counts=float(y[pre].mean()), pre_sd_counts=float(y[pre].std(ddof=1)),
        global_V_tail_mean_counts=float(v[tail].mean()), all_wavelength_pixel_count=int(len(w)),
        global_scalar_diagnostic_counts_per_pixel=float(v[tail].mean()/len(w)),
        global_scalar_diagnostic_not_applied=True,
        semilog_display='Subtract primary fitted C only for panel display; no renormalization. Nonpositive values omitted on log panel only; retained in NPZ/XLSX and linear plots/fits.',
        no_steps=['No per-wavelength background subtraction in final analysis', 'No global scalar subtraction in final analysis', 'No decay smoothing', 'No time binning for fit', 'No negative clipping', 'No normalization', 'No detector sensitivity correction', 'No spectral response deconvolution', 'No IRF convolution/deconvolution', 'No wavelength-dependent time-zero correction', 'No multi-exponential fit', 'No temperature/power/repeat pooling'],
        exploratory_processing='An initial, discarded exploration subtracted per-wavelength prepeak means and produced many weak local peaks. Final band is selected from the raw spectrum as documented, not that discarded selection; prepeak level is not flat. Temporary exploratory image replaced by final documented diagnostics.',
        uncertainty_note='Conditional least-squares SE excludes baseline model, IRF, wavelength window and interval systematics. Poisson reduced chi-square is only an approximate diagnostic, not a calibrated goodness-of-fit test.',
        fitting_reference=dict(title='Time-resolved fluorescence methods (IUPAC Technical Report)', year=2014, doi='10.1515/pac-2013-0912', url=REFERENCE_URL, relevance='Equations 1-3 distinguish intrinsic exponential response from measured convolution. No sample-specific lifetime or IRF values imported.'),
        software=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, pandas=pd.__version__, matplotlib=matplotlib.__version__),
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        reader_sha256=hashlib.sha256((ROOT/'src/tlab_analysis/trpl.py').read_bytes()).hexdigest(),
        fits=fits)
    np.savez_compressed(OUT/'analysis_data.npz',
                        stored_time=t_stored, stored_wavelength=w_stored,
                        time_ns=t, time_after_band_peak_ns=dt, wavelength_nm=w,
                        raw_image=raw.astype(np.uint16), raw_v=v,
                        valid_time_mask=valid, excluded_zero_edge_mask=edge,
                        spectrum_time_mask=spectrum_mask, raw_spectrum=spectrum,
                        smoothed_spectrum_for_selection=smoothed,
                        detected_peak_indices=peaks, band_mask=band,
                        raw_band_trace=y, tail_mask=tail, pre_mask=pre,
                        primary_baseline_subtracted_trace_for_log=corrected_for_log,
                        semilog_positive_visible_mask=log_visible,
                        residual_blocks=blocks_df.to_numpy(),
                        fit_covariances=np.array(covariances),
                        metadata_json=np.array(json.dumps(metadata, ensure_ascii=False)), **arrays)
    (OUT/'analysis_conditions.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2)+'\n')
    traces = pd.DataFrame(dict(time_ns=t,time_after_peak_ns=dt,raw_band_counts=y,
                               raw_all_wavelength_V=v,valid_time=valid,spectrum_time=spectrum_mask,
                               tail_reference=tail,pre_reference=pre,
                               primary_fit_used=fitmask,baseline_subtracted_for_log=corrected_for_log,
                               positive_on_log=log_visible,primary_prediction=prediction,
                               primary_residual=residual,whole_prediction=arrays['free_0_500_prediction'],
                               whole_residual=arrays['free_0_500_residual']))
    spectra = pd.DataFrame(dict(wavelength_nm=w,raw_time_sum=spectrum,
                                smoothed_detection_only=smoothed,selected_band=band,
                                detected_peak=np.isin(np.arange(len(w)),peaks)))
    with pd.ExcelWriter(OUT/'analysis.xlsx',engine='openpyxl') as writer:
        pd.DataFrame(fits).to_excel(writer,sheet_name='single_exp_fits',index=False)
        traces.to_excel(writer,sheet_name='time_traces',index=False)
        spectra.to_excel(writer,sheet_name='spectrum_selection',index=False)
        blocks_df.to_excel(writer,sheet_name='residual_blocks',index=False)
        pd.DataFrame([{'key':k,'value':json.dumps(vv,ensure_ascii=False)} for k,vv in metadata.items()]).to_excel(writer,sheet_name='conditions',index=False)

    plt.rcParams.update({'font.size':10,'axes.grid':True,'grid.alpha':.2,'figure.dpi':150})
    blue, red, orange = '#17698c', '#c14343', '#dd8b21'
    # Full provenance: all source pixels, exact masks, selection filter, and raw trace.
    fig, ax = plt.subplots(2,2,figsize=(13,8.3),layout='constrained')
    mesh=ax[0,0].pcolormesh(w,t,raw,shading='nearest',cmap='viridis',rasterized=True)
    fig.colorbar(mesh,ax=ax[0,0],label='Raw counts / image pixel')
    ax[0,0].axvline(w[left],color='white',lw=1);ax[0,0].axvline(w[right],color='white',lw=1)
    ax[0,0].axhline(t[global_peak_index],color='red',ls='--',lw=1)
    ax[0,0].axhline(990,color='white',ls='--',lw=1)
    ax[0,0].set(xlabel='Wavelength (nm; stored axis x4)',ylabel='Stored time (ns)',title='(a) Raw 480 x 640 streak image; white lines = band')
    for axis,zoom in [(ax[0,1],False),(ax[1,0],True)]:
        axis.plot(w,spectrum,color='#a7bac6',lw=.8,label='Raw time sum')
        axis.plot(w,smoothed,color=blue,lw=1.3,label='9-pixel SG, selection only')
        axis.plot(w[peaks],smoothed[peaks],'o',ms=4,color=blue)
        axis.axvspan(w[left],w[right],color=blue,alpha=.13,label=f'Selected {w[left]:.2f}-{w[right]:.2f} nm')
        axis.plot(w[peak],smoothed[peak],'*',ms=12,color=red)
        axis.plot(w[[left,right]],smoothed[[left,right]],'v',color=red,ms=6)
        axis.set(xlabel='Wavelength (nm)',ylabel='Time-summed raw counts / wavelength pixel',
                 title=('(c) Valley-to-valley window; 55 wavelength pixels' if zoom else '(b) Peak-to-990 ns spectrum; strongest resonance'))
        if zoom:axis.set_xlim(w[left]-9,w[right]+9)
        axis.legend(fontsize=8)
    a=ax[1,1];a.plot(t,y,color=blue,lw=1,label='Raw selected-band sum')
    a.scatter(t[pre],y[pre],s=8,color='#888888',label='Prepeak reference (not subtracted)')
    a.scatter(t[tail],y[tail],s=12,color=orange,label='950-990 ns reference')
    a.axhline(primary['baseline_counts'],color=red,ls='--',label=f"Fitted C={primary['baseline_counts']:.1f}")
    a.scatter(t[edge],y[edge],marker='x',color='black',label='Zero edge rows, excluded')
    a.axvline(990,color='black',ls=':',lw=1)
    a.set(xlabel='Stored time (ns)',ylabel='Raw band sum (counts / time pixel)',title='(d) Full trace; background references and excluded edge')
    a.legend(fontsize=8)
    fig.suptitle('1537 | 10 K | 1 mW | source and one-resonance selection',fontsize=15)
    fig.savefig(vis/'01_source_and_selection.png');plt.close(fig)

    # Main readable result: measured curve, one exponential and observed deviations.
    fig, ax = plt.subplots(2,2,figsize=(13,8.4),layout='constrained')
    a=ax[0,0]
    a.plot(w,spectrum,color='#a7bac6',lw=.9,label='Raw spectrum')
    a.plot(w,smoothed,color=blue,lw=1.4,label='Smoothed for selection only')
    a.axvspan(w[left],w[right],color=blue,alpha=.16)
    a.plot(w[peak],smoothed[peak],'*',color=red,ms=13)
    a.plot(w[[left,right]],smoothed[[left,right]],'v',color=red)
    a.set(xlim=(485,535),xlabel='Wavelength (nm)',ylabel='Time-summed raw counts / wavelength pixel',
          title=f'(a) Strongest peak {w[peak]:.2f} nm; band {w[left]:.2f}-{w[right]:.2f} nm')
    a.legend(fontsize=8)
    a=ax[0,1]
    m=valid&(dt>=-15)&(dt<=520)
    a.plot(dt[m],y[m],'.',ms=3,color=blue,label='Raw band sum (no smoothing)')
    a.plot(dt[fitmask],prediction[fitmask],color=red,lw=1.6,label=f"10-500 ns fit: tau={primary['tau_ns']:.1f} ns")
    early=valid&(dt>=0)&(dt<10)
    a.plot(dt[early],prediction[early],color=red,ls='--',lw=1.2)
    wm=arrays['free_0_500_mask']
    a.plot(dt[wm],arrays['free_0_500_prediction'][wm],color=orange,ls='--',lw=1.2,label=f"0-500 ns fit: tau={whole['tau_ns']:.1f} ns")
    a.axhline(primary['baseline_counts'],color=red,ls=':',lw=1)
    a.axvspan(0,10,color=orange,alpha=.15)
    a.set(xlim=(-10,505),xlabel='Time after band peak (ns)',ylabel='Raw band sum (counts / time pixel)',title='(b) Single exponential + fitted constant background')
    a.legend(fontsize=8)
    a=ax[1,0]
    m=log_visible&(dt>=0)&(dt<=500)
    a.semilogy(dt[m],corrected_for_log[m],'.',ms=3,color=blue,label='Data minus fitted C (display only)')
    a.semilogy(dt[fitmask],prediction[fitmask]-primary['baseline_counts'],color=red,lw=1.6,label='Single-exponential term')
    a.semilogy(dt[early],prediction[early]-primary['baseline_counts'],color=red,ls='--',lw=1.2)
    a.axvspan(0,10,color=orange,alpha=.15)
    a.set(xlim=(0,505),xlabel='Time after band peak (ns)',ylabel='Band counts minus fitted C',title='(c) Semilog; C from the 10-500 ns fit; no normalization')
    a.legend(fontsize=8)
    a=ax[1,1]
    a.axhspan(-tail_sd,tail_sd,color=blue,alpha=.13,label=f'Tail SD +/-{tail_sd:.1f} counts')
    a.plot(dt[fitmask],residual[fitmask],'.',ms=3,color=blue,label='10-500 ns fit residual')
    b=blocks_df[blocks_df.start_ns>=10]
    a.errorbar(b.mean_t_ns,b.mean_residual_counts,yerr=b.standard_error_from_tail_sd,fmt='o-',ms=3,color=red,lw=1,label='20 ns block means (diagnostic only)')
    a.axhline(0,color='black',lw=.8)
    a.set(xlim=(0,505),xlabel='Time after band peak (ns)',ylabel='Data - model (counts)',title=f"(d) Fitted interval: R2={primary['r_squared']:.4f}; RMSE={primary['rmse_counts']:.1f} counts")
    a.legend(fontsize=8)
    fig.suptitle('1537 TRPL | 10 K, 1 mW | one resonance | single-exponential check',fontsize=15)
    fig.savefig(vis/'02_decay_and_single_exponential.png');fig.savefig(vis/'02_decay_and_single_exponential.pdf');plt.close(fig)

    fig,ax=plt.subplots(2,2,figsize=(12.6,8),layout='constrained')
    a=ax[0,0];m=valid&(dt>=-5)&(dt<=45)
    a.plot(dt[m],y[m],'.-',color=blue,ms=4,label='Raw trace')
    a.plot(dt[m],prediction[m],color=red,label='10-500 ns fit, extrapolated')
    a.plot(dt[m],arrays['free_0_500_prediction'][m],color=orange,ls='--',label='0-500 ns fit')
    a.axvspan(0,10,color=orange,alpha=.15)
    a.set(xlabel='Time after peak (ns)',ylabel='Raw counts / time pixel',title='(a) Prompt region: 10 ns cutoff is not a measured IRF')
    a.legend(fontsize=8)
    a=ax[0,1];m=valid&(dt>=0)&(dt<=500)
    a.plot(dt[m],residual[m],'.',ms=3,color=red,label='10-500 ns fit (also extrapolated early)')
    a.plot(dt[m],arrays['free_0_500_residual'][m],'.',ms=3,color=orange,label='0-500 ns fit')
    a.axhline(0,color='black',lw=.7);a.axhspan(-tail_sd,tail_sd,color=blue,alpha=.12)
    a.set(xlabel='Time after peak (ns)',ylabel='Data - model (counts)',title='(b) Residuals including the prompt region')
    a.legend(fontsize=8)
    a=ax[1,0];cut=[f for f in fits if f['end_requested_ns']==500 and f['baseline_mode']=='free']
    a.plot([f['start_requested_ns'] for f in cut],[f['tau_ns'] for f in cut],'o-',color=blue)
    a.axhline(primary['tau_ns'],color=red,ls='--',label='Primary fit')
    a.set(xlabel='Fit start after peak (ns); end fixed at 500 ns',ylabel='Apparent tau (ns)',title='(c) Sensitivity to removing early points')
    a.legend(fontsize=8)
    a=ax[1,1];a.plot(dt[fitmask],residual[fitmask],'.',ms=3,color=red,label=f"Free C: tau={primary['tau_ns']:.1f} ns")
    a.plot(dt[fm],fr[fm],'.',ms=3,color='#789c37',label=f"C fixed to tail: tau={fixed['tau_ns']:.1f} ns")
    a.axhline(0,color='black',lw=.7)
    a.set(xlabel='Time after peak (ns)',ylabel='Data - model (counts)',title='(d) Baseline sensitivity; tail may retain emission')
    a.legend(fontsize=8)
    fig.suptitle('Interval/background diagnostics; all fits use unsmoothed raw counts',fontsize=14)
    fig.savefig(vis/'03_fit_sensitivity.png');plt.close(fig)

    lines = [f"| {f['fit_id']} | {f['start_actual_ns']:.2f}–{f['end_actual_ns']:.2f} | {f['n']} | {f['tau_ns']:.2f} | {f['baseline_counts']:.2f} | {f['rmse_counts']:.2f} | {f['r_squared']:.5f} |" for f in fits]
    report = f'''# 1537・10 K：共振ピーク1個分のTRPL減衰

解析日：2026-11-04（日本時間）。対象は10 K、励起1 mW、10000 framesの1測定。異なる温度・強度・繰返し測定を混合していない。

## 結果

時間積算した生スペクトルで最大の共振ピークは **{w[peak]:.3f} nm**。隣接するピークとの間の谷を境界とし、**{w[left]:.3f}–{w[right]:.3f} nm（{int(band.sum())}波長画素、画素中心の幅{w[right]-w[left]:.3f} nm）**を切り取った。

減衰曲線は各時刻の選択55画素の生カウントの和。ピーク時刻は保存時刻の **{t[peak_index]:.3f} ns**、これを時間原点とする。

単一指数＋定数背景 `I(t)=A exp(-t/τ)+C` を生カウントの通常軸で等重み最小二乗フィットした。

- **10–500 ns**：τ = **{primary['tau_ns']:.2f} ns**、C = {primary['baseline_counts']:.2f} counts/time pixel、R² = {primary['r_squared']:.5f}、残差RMS = {primary['rmse_counts']:.2f} counts。
- **0–500 ns**：τ = **{whole['tau_ns']:.2f} ns**、R² = {whole['r_squared']:.5f}、残差RMS = {whole['rmse_counts']:.2f} counts。初期0–10 nsは10–500 nsモデルの外挿より平均{residual[early].mean():.1f} counts高い。
- 950–990 nsの帯域和は平均{tail_mean:.2f}、標本標準偏差{tail_sd:.2f} counts（{int(tail.sum())}点）。10–500 ns残差RMSはこの標準偏差の{primary['rmse_counts']/tail_sd:.2f}倍。発光中は生カウントが高く、同じノイズ幅とは限らない。
- 10–500 nsのPoisson分散を仮定した参考χ²/自由度は{primary['poisson_reduced_chi_square_diagnostic']:.2f}。検出器の独立性・ノイズモデルを校正していないため、統計的な合否判定には使わない。
- 背景Cを後端平均に固定するとτ = **{fixed['tau_ns']:.2f} ns**。自由Cとの差は{primary['tau_ns']-fixed['tau_ns']:.2f} ns。後端を完全な暗信号とみなせるかは未確認。

**判断：初期約10 nsを除いた主な減衰は、単一指数で近似する出発点として妥当。ただしピーク直後まで含む全減衰を、単一指数だけで十分に記述できるとは言えない。** フィット開始時刻・背景でτが変わるため、131 nsは今回の条件での見かけの時定数。単一寿命・同一QDサイズの同定ではない。

## 処理と境界

1. 元画像：`{SOURCE}`。SHA-256：`{metadata['source_sha256']}`。
2. 既存リーダーで480×640画素を読む。波長は既存TRPL解析と同じ保存軸×4、時間はヘッダーのusをnsへ×1000。波長の絶対校正を新規実施していない。ヘッダーのグレーティング記録600g/mmとファイル名のgrating500nmを混同しない。
3. 全波長和Vの最大時刻から990 ns以下までを時間方向に生カウント単純和（{int(spectrum_mask.sum())}点、実際の範囲{t[spectrum_mask][0]:.3f}–{t[spectrum_mask][-1]:.3f} ns）。時間・波長の積分重みを掛けない。生スペクトルを見ているため、最大ピークには定常的な信号も含まれ得る。
4. スペクトルのピーク・谷選定だけにSavitzky–Golay 9画素・2次（mode=interp、窓の両端の幅約{w[8]-w[0]:.3f} nm）を適用。prominenceは平滑スペクトルの最大−最小の5%、ピーク間隔は10画素以上。最大強度ピークを選び、隣接する有意ピークとの間の最小値を左右の谷とする。両端の谷画素を含む。検出ピークは {', '.join(f'{x:.3f}' for x in w[peaks])} nm。
5. 選択帯域の各時刻の生カウント和を用いる。画像や減衰曲線には背景補正・平滑化・時間平均・しきい値処理・規格化・負値クリップ・感度補正を一切行わない。最終解析では波長依存背景も全波長V由来スカラーも引いていない。
6. 背景はフィットの定数Cで推定。950–990 nsおよびピーク前150–50 nsは比較参照のみ。前方の信号も時間変化しており、暗信号とは認定しない。全波長Vの後端平均を640で割ったスカラーは{metadata['global_scalar_diagnostic_counts_per_pixel']:.4f} counts/pixelで、55画素分でも{metadata['global_scalar_diagnostic_counts_per_pixel']*band.sum():.2f} counts。帯域の実後端平均{tail_mean:.2f}とは異なり、これを当該帯域の背景へ代用していない。
7. 元画像の全ゼロ行{np.flatnonzero(edge).tolist()}は除外。990 nsを超える非ゼロ行{metadata['excluded_nonzero_rows_after_990_ns']}も解析に含めない。全画像と全点はNPZに残し、全トレース図に除外行を示す。
8. フィットの主区間はピーク後10–500 ns（実画素中心{primary['start_actual_ns']:.3f}–{primary['end_actual_ns']:.3f} ns、{primary['n']}点）。10 nsは初期の逸脱を見て置いた探索的境界で、装置応答幅の測定値ではない。0/5/20/50/100 ns開始および終点200/300 nsの感度確認を残す。
9. 片対数パネルだけに主フィットのCを引いた強度を表示。0以下の点は対数上に表示できないため同パネルのみ省く。数値・通常軸・フィットでは保持。残差の20 ns区間平均は診断表示だけで、フィットには使わない。
10. IRF畳込み・デコンボリューション、波長ごとの時間ゼロ補正、多指数モデルの当てはめは未実施。今回確認した単一指数からQDサイズの一意性を結論しない。

## 区間・背景の感度

| フィットID | 実区間（ピーク後ns） | 点数 | τ (ns) | C (counts) | 残差RMS (counts) | R² |
|---|---:|---:|---:|---:|---:|---:|
''' + '\n'.join(lines) + f'''

主フィットのτの条件付き標準誤差は{primary['tau_conditional_se_ns']:.2f} ns。ただし区間・背景・IRF・波長範囲の系統差を含まないため、この値だけで寿命の確度を表さない。

## 図・数値・再実行

- [主図：スペクトル・減衰・片対数・残差](visualize/02_decay_and_single_exponential.png)（[PDF](visualize/02_decay_and_single_exponential.pdf)）。
- [元画像・切り取り・全時間軸・参照点](visualize/01_source_and_selection.png)。
- [初期領域・残差・開始時刻と背景の感度](visualize/03_fit_sensitivity.png)。
- [Excel](analysis.xlsx)：条件、スペクトル、全時間点、フィット表、診断区間平均。
- [NPZ](analysis_data.npz)：元画像、保存軸と換算軸、全マスク、全予測・残差、条件JSON等の統合数値。
- [条件JSON](analysis_conditions.json)、[再実行コード](analyze.py)。

```bash
cd /home/clann/takeuchilab
.venv/bin/python data_PL/output/2026-11-04_1537_TRPL_single_resonance/analyze.py
```

測定日はフォルダ表記2026.5.15と埋込Date:2011/09/19が不一致のため未確定。解析日と測定日を混同しない。ファイル名に基づく励起強度・温度は独立に校正していない。元データは読取専用で変更していない。

## 解釈の限界と参考資料

初期の速い変化が別の発光成分・励起漏れ・装置応答のどれによるかは未確定。入力パルス・装置応答を含む観測曲線と内在的指数応答の区別は、[IUPAC Technical Report, eqs. 1–3]({REFERENCE_URL})を参照した。この文献から試料固有の寿命やIRF数値を導入していない。

波長窓を狭めることで選ぶのは発光波長の範囲である。今回の近似の良さだけから、同一サイズ・同一In組成・単一量子ドット集団であるとは言えない。ユーザーの「見てみる価値はある」という仮説の最初の可視化として扱う。
'''
    (OUT/'README.md').write_text(report)
    # Remove only our own temporary exploration, whose processing was discarded.
    (vis/'00_exploration.png').unlink(missing_ok=True)
    print(json.dumps(dict(band_nm=[float(w[left]),float(w[right])],peak_nm=float(w[peak]),primary=primary,whole=whole,tail_sd=tail_sd,output=str(OUT)),indent=2))


if __name__ == '__main__':
    main()
