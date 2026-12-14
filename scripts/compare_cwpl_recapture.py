"""Compare archived CWPL with the QD-removal proxy of the directional model."""

import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[1]
CWPL = ROOT / "data_PL/2026/CWPL/AlGaN_temperature"
MODEL = ROOT / "nextnano/output/2026-12-10_1541_Al_directional"
OUTPUT = ROOT / "data_PL/output/2026-12-10_CWPL_recapture_comparison"
SAMPLES = ((1537, 0), (1541, 10), (1542, 20))
COLORS = ("#657484", "#267197", "#b74e27")
REFERENCE_K = 50


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_summary(sample, al):
    path = CWPL / f"{sample}_CWPL_Arrhenius_Summary_2026.{ 'csv' if sample == 1537 else 'xlsx'}"
    if path.suffix == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as file:
            rows = list(csv.reader(file))
            sheet_name = None
    else:
        with path.open("rb") as file:
            book = load_workbook(file, read_only=True, data_only=True)
            try:
                sheet = book.active
                rows = list(sheet.values)
                sheet_name = sheet.title
            finally:
                book.close()
    assert f"Al:{al}%" in rows[1][1]
    assert "絶対温度" in rows[15][1] and "積分発光強度" in rows[15][6]
    subset = rows[16:28]
    t = np.array([float(r[1]) for r in subset])
    intensity = np.array([float(r[6]) for r in subset])
    assert len(t) == 12 and np.all(np.diff(t) > 0) and np.all(np.isfinite(intensity) & (intensity > 0))
    ref, = np.flatnonzero(t == REFERENCE_K)
    return {
        "file":str(path.relative_to(ROOT)), "sha256":sha(path), "sheet":sheet_name, "ranges":["B17:B28","G17:G28"],
        "measurement_date_source_text":rows[3][1], "excitation_source_text":rows[2][1],
        "temperature_K":t, "integrated_intensity_au":intensity,
        "lowest_K":t[0], "baseline_50K_au":intensity[ref],
        "relative_percent_at_50K":100*intensity/intensity[ref],
        "relative_percent_at_lowest":100*intensity/intensity[0],
    }


def run():
    model_source = MODEL / "directional_summary.json"
    model_arrays = MODEL / "directional_plot_data.npz"
    model = json.loads(model_source.read_text(encoding="utf-8"))
    states = model["rates_assumptions"]["terminal_order"]
    h, l = states.index("H"), states.index("L")
    obs, proxy = {}, {}
    fig, (ax_raw, ax_rel, ax_model) = plt.subplots(1,3,figsize=(14.3,4.9),layout="constrained")
    with np.load(model_arrays) as arrays:
        grid = arrays["temperature_K"]
        ref, = np.flatnonzero(grid == REFERENCE_K)
        at_300, = np.flatnonzero(grid == 300)
        for (sample, al), color in zip(SAMPLES, COLORS):
            obs[sample] = data = read_summary(sample, al)
            temp = data["temperature_K"]
            ax_raw.semilogy(temp,data["integrated_intensity_au"],"o-",c=color,ms=4,
                            label=f"{sample}  ·  Al {al}%")
            ax_rel.semilogy(temp,data["relative_percent_at_50K"],"o-",c=color,ms=4,
                            label=f"{sample}  ·  Al {al}%")
            terminal = arrays[f"{al}/hole/terminal"]
            np.testing.assert_allclose(terminal.sum(axis=0), 1)
            np.testing.assert_allclose(terminal[:,at_300], model["at_300K"][str(al)]["hole"]["terminal"])
            fraction = terminal[h] + terminal[l]
            percentage = 100*fraction/fraction[ref]
            proxy[al] = {"fraction":fraction, "relative_percent_at_50K":percentage}
            ax_model.semilogy(grid,percentage,c=color,label=f"Al {al}%")
            print(sample, f'300 K: {data["integrated_intensity_au"][-1]:.1f} a.u.; '
                  f'{data["relative_percent_at_50K"][-1]:.4f}% of 50 K; '
                  f'{data["relative_percent_at_lowest"][-1]:.4f}% of lowest; '
                  f'model {percentage[at_300]:.4f}% of 50 K')

    assert len({item["excitation_source_text"] for item in obs.values()})==1
    common = sorted(set.intersection(*(set(item["temperature_K"]) for item in obs.values())))
    assert common == list(np.arange(50,301,25))
    for ax in (ax_raw, ax_rel, ax_model):
        ax.set(xlabel="Temperature (K)", xlim=(0,305))
        ax.axvline(REFERENCE_K,c="#a6a9ad",ls=":",lw=1)
        ax.grid(axis="y",alpha=.22,which="both")
    ax_raw.set(title="A · Archived CWPL",ylabel="Integrated PL (a.u.)")
    ax_raw.legend(fontsize=8,loc="upper right")
    for ax in (ax_rel,ax_model):
        ax.set_ylim(1.6,130)
    ax_rel.set(title="B · CWPL normalized at 50 K",ylabel="Integrated PL relative to 50 K (%)")
    ax_model.set(title="C · 1541 fixed structure · hole-only proxy",
                 ylabel="QD-removal probability relative to 50 K (%)")
    ax_model.legend(fontsize=8,loc="lower left")
    fig.suptitle("CWPL and the modeled effect of suppressing WL hole escape")
    OUTPUT.mkdir(exist_ok=True)
    (OUTPUT/"visualize").mkdir(exist_ok=True)
    fig.savefig(OUTPUT/"visualize/01_cwpl_and_model.png",dpi=165)
    plt.close(fig)
    serializable = lambda m: {str(k):{p:(v.tolist() if isinstance(v,np.ndarray) else v)
                                       for p,v in r.items()} for k,r in m.items()}
    result = {
        "reference_temperature_K":REFERENCE_K, "common_measured_temperature_K":common,
        "measured":serializable(obs), "model_fixed_1541":serializable(proxy),
        "model_grid_K":grid.tolist(), "model_sources":{str(p.relative_to(ROOT)):sha(p)
                                                        for p in (model_source,model_arrays)},
        "model_settings":model["rates_assumptions"],
        "cwpl_processing":"Use archived integrated values, retain all 12 rows per specimen. No interpolation, new spectral fit, background adjustment, clipping, peak selection or absolute cross-sample calibration.",
        "model_comparison":"Use terminal H+L hole fraction as a relative emission proxy under fixed carrier generation and fixed probability of photon emission per QD-channel removal. No fitted parameter or joint electron-hole model.",
    }
    (OUTPUT/"comparison.json").write_text(
        json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")


if __name__=="__main__":
    run()
