from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

SAMPLES = {
    "1537": (((105, 172), (214, 278), (317, 378)), ((12, 89), (175, 212), (279, 314), (394, 505))),
    "1541": (((111, 181), (235, 306), (355, 428)), ((12, 100), (184, 226), (309, 349), (446, 495))),
    "1542": (((133, 200), (248, 327), (367, 442)), ((12, 114), (203, 245), (329, 363), (452, 503))),
}
STRIPS = ((130, 230), (230, 330), (330, 430), (430, 530), (530, 630))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("tem_root", type=Path)
    args = parser.parse_args()
    output = Path(__file__).resolve().parent
    source = output.parent / "2026-12-03_AlGaN_EDS_width" / "measure_al_bands.py"
    spec = importlib.util.spec_from_file_location("eds_profile", source)
    eds = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = eds
    spec.loader.exec_module(eds)
    results = {}
    fig, axes = plt.subplots(3, 2, figsize=(11, 12), layout="constrained",
                             gridspec_kw={"width_ratios": [1.25, 1]})
    for (sample, (peaks, valleys)), (map_ax, ax) in zip(SAMPLES.items(), axes):
        path = args.tem_root / sample / "eds" / "SI 1000 kx HAADF-BF-In-wt.jpg"
        with Image.open(path) as image:
            rgb = np.asarray(image.convert("RGB"))
        h, w, _ = rgb.shape
        eds.BAR_ROWS = (h-32, h)
        scale = eds.scale_bar(rgb)
        nm = scale["nm_per_pixel"]
        settings = eds.MapSettings(sample, 1, peaks, valleys)
        profiles = []
        map_ax.imshow(rgb, interpolation="none",
                      extent=(-0.5*nm, (w-0.5)*nm, (h-0.5)*nm, -0.5*nm))
        for k, (a, b) in enumerate(STRIPS):
            profile = rgb[:, a:b, settings.channel].mean(axis=1)
            bands = eds.widths(profile, settings, nm)
            profiles.append({"columns_px": [a,b], "signal_by_row": profile.tolist(),
                             "bands": bands})
            color = plt.get_cmap("tab10")(k)
            map_ax.axvline((a-0.5)*nm, color=color, linewidth=1)
            ax.plot(profile, np.arange(h)*nm, color=color, lw=1.0, label=f"x pixels {a}–{b-1}")
            for band in bands:
                lo, hi = band["edges_nm_from_image_top_pixel_center"]
                map_ax.hlines([lo, hi], (a-.5)*nm, (b-.5)*nm, color=color, lw=1)
                ax.vlines(band["half_height_level"], lo, hi, color=color, lw=2)
        map_ax.axvline((STRIPS[-1][1]-0.5)*nm, color="white", linewidth=1)
        for windows, shade in ((valleys, "#eef0f2"), (peaks, "#fff2d2")):
            for a, b in windows:
                ax.axhspan((a-.5)*nm, (b-.5)*nm, color=shade, lw=0, zorder=0)
        map_ax.set(ylim=(53,0), xlabel="Image x (nm)", ylabel="Image depth (nm)",
                   title=f"{sample} | In map and selected strips")
        ax.set(ylim=(53,0), xlim=(0,255), xlabel="Green JPEG channel level (0–255)",
               title=f"{sample} | In-rich band widths")
        numbers = np.array([[b["apparent_fwhm_nm"] for b in s["bands"]] for s in profiles])
        lower = numbers.min(axis=0)
        results[sample] = {"source":str(path.resolve()),"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
                           "image_width_height_px":[w,h],"scale":scale,
                           "peak_windows_px":peaks,"valley_windows_px":valleys,
                           "profiles":profiles,"narrowest_fwhm_by_band_nm":lower.tolist()}
    handles, labels = axes[0,1].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside lower center",ncols=5,fontsize=8,frameon=False)
    values = [x for record in results.values() for x in record["narrowest_fwhm_by_band_nm"]]
    midpoint = (min(values)+max(values))/2
    record = {"samples":results,"provisional_wl_proxy_nm":round(midpoint,1),
              "midpoint_unrounded_nm":midpoint,"lower_envelope_range_nm":[min(values),max(values)],
              "method":"Five equal-column strips per image. Each band uses the narrowest of five measured FWHMs. WL proxy is the midpoint of the range of these values, rounded to 0.1 nm. The In-rich width includes adjacent QD or resolution contributions and does not isolate WL.",
              "profile_operations":"Green JPEG channel, average by row; baseline from flanking minima; linearly interpolated half-height crossings. No smoothing, clipping, fitting, normalization, tilt correction or resolution deconvolution."}
    (output/"measurement.json").write_text(json.dumps(record,indent=2)+"\n",encoding="utf-8")
    (output/"visualize").mkdir(exist_ok=True)
    fig.savefig(output/"visualize"/"in_widths.png",dpi=155)
    print({s:r["narrowest_fwhm_by_band_nm"] for s,r in results.items()})
    print("Midpoint from lower envelope (nm):", midpoint, "rounded:", round(midpoint,1))


if __name__ == "__main__":
    main()

