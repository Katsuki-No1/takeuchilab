from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image


@dataclass(frozen=True)
class MapSettings:
    sample: str
    channel: int
    peak_windows: tuple[tuple[int, int], ...]
    valley_windows: tuple[tuple[int, int], ...]


SETTINGS = (
    MapSettings("1541", 2, ((32, 90), (153, 211), (280, 338), (410, 465)),
                ((0, 25), (98, 145), (224, 268), (350, 400), (478, 512))),
    MapSettings("1542", 1, ((64, 111), (187, 230), (306, 348), (427, 470)),
                ((0, 47), (126, 175), (248, 285), (365, 405), (480, 512))),
)
COLUMN_WINDOWS = {"full": (130, 650), "left": (130, 390), "right": (390, 650)}
BAR_COLUMNS = (0, 150)
BAR_ROWS = (480, 512)
BAR_NM = 10.0
WHITE_THRESHOLD = 220


def scale_bar(rgb: np.ndarray) -> dict:
    x0, x1 = BAR_COLUMNS
    y0, y1 = BAR_ROWS
    rows = []
    for y in range(y0, y1):
        white = np.flatnonzero((rgb[y, x0:x1] >= WHITE_THRESHOLD).all(axis=1))
        runs = np.split(white + x0, np.flatnonzero(np.diff(white) != 1) + 1)
        run = max(runs, key=len)
        if len(run) >= 70:
            rows.append((y, int(run[0]), int(run[-1]) + 1))
    if len(rows) < 2 or len({r[1:] for r in rows}) != 1:
        raise ValueError(f"Could not identify an unambiguous scale bar: {rows}")
    start, stop = rows[0][1:]
    return {"bar_nm": BAR_NM, "white_threshold_rgb": WHITE_THRESHOLD,
            "search_columns": BAR_COLUMNS, "search_rows": BAR_ROWS,
            "detected_rows": [r[0] for r in rows], "detected_columns": [start, stop],
            "bar_pixels": stop - start, "nm_per_pixel": BAR_NM / (stop - start)}


def extremum(profile: np.ndarray, window: tuple[int, int], function) -> int:
    start, stop = window
    return start + int(function(profile[start:stop]))


def crossing(profile: np.ndarray, first: int, second: int, threshold: float) -> float:
    return first + (second - first) * (threshold - profile[first]) / (
        profile[second] - profile[first]
    )


def widths(profile: np.ndarray, settings: MapSettings, nm_per_pixel: float) -> list[dict]:
    valleys = [extremum(profile, window, np.argmin) for window in settings.valley_windows]
    bands = []
    for index, window in enumerate(settings.peak_windows):
        peak = extremum(profile, window, np.argmax)
        left_valley, right_valley = valleys[index:index + 2]
        baseline = (profile[left_valley] + profile[right_valley]) / 2.0
        threshold = (baseline + profile[peak]) / 2.0
        left_candidates = np.flatnonzero(profile[left_valley:peak] < threshold)
        right_candidates = np.flatnonzero(profile[peak + 1:right_valley + 1] < threshold)
        if left_candidates.size == 0 or right_candidates.size == 0:
            raise ValueError(f"No half-height crossing in {settings.sample} band {index + 1}")
        left_below = left_valley + int(left_candidates[-1])
        right_below = peak + 1 + int(right_candidates[0])
        top = crossing(profile, left_below, left_below + 1, threshold)
        bottom = crossing(profile, right_below - 1, right_below, threshold)
        bands.append({"band_from_image_top": index + 1,
                      "peak_row_px": peak, "peak_level": float(profile[peak]),
                      "valley_rows_px": [left_valley, right_valley],
                      "valley_levels": [float(profile[left_valley]), float(profile[right_valley])],
                      "baseline_level": float(baseline), "half_height_level": float(threshold),
                      "crossing_pairs_px": [[left_below, left_below + 1],
                                            [right_below - 1, right_below]],
                      "edge_rows_px": [float(top), float(bottom)],
                      "edges_nm_from_image_top_pixel_center": [float(top * nm_per_pixel),
                                                               float(bottom * nm_per_pixel)],
                      "center_nm": float((top + bottom) * nm_per_pixel / 2.0),
                      "apparent_fwhm_nm": float((bottom - top) * nm_per_pixel)})
    return bands


def analyze(path: Path, settings: MapSettings) -> tuple[np.ndarray, dict]:
    with Image.open(path) as im:
        rgb = np.asarray(im.convert("RGB"))
    calibration = scale_bar(rgb)
    nm_per_pixel = calibration["nm_per_pixel"]
    profiles = {}
    for label, (start, stop) in COLUMN_WINDOWS.items():
        profile = rgb[:, start:stop, settings.channel].mean(axis=1)
        bands = widths(profile, settings, nm_per_pixel)
        profiles[label] = {"columns_px": [start, stop], "signal_by_row": profile.tolist(),
                           "bands": bands}
    band_widths = [band["apparent_fwhm_nm"] for band in profiles["full"]["bands"]]
    centers = [band["center_nm"] for band in profiles["full"]["bands"]]
    between_bands = [
        b["edges_nm_from_image_top_pixel_center"][0] - a["edges_nm_from_image_top_pixel_center"][1]
        for a, b in zip(profiles["full"]["bands"][:-1], profiles["full"]["bands"][1:])
    ]
    return rgb, {
        "source": str(path.resolve()), "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "image_width_height_px": [int(rgb.shape[1]), int(rgb.shape[0])],
        "settings": asdict(settings), "channel_name": ("red", "green", "blue")[settings.channel],
        "calibration": calibration, "profiles": profiles,
        "summary": {"bands": len(band_widths), "full_strip_mean_fwhm_nm": float(np.mean(band_widths)),
                    "full_strip_min_max_fwhm_nm": [min(band_widths), max(band_widths)],
                    "full_strip_sd_across_bands_nm": float(np.std(band_widths, ddof=1)),
                    "interband_center_spacing_nm": np.diff(centers).tolist(),
                    "interband_half_height_gap_nm": between_bands},
    }


def plot(dataset: list[tuple[np.ndarray, dict]], path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 10), layout="constrained",
                             gridspec_kw={"width_ratios": (1.28, 1)})
    y_max = max(rgb.shape[0] * result["calibration"]["nm_per_pixel"]
                for rgb, result in dataset)
    x_signal_max = 1.04 * max(max(profile["signal_by_row"])
                              for _, result in dataset for profile in result["profiles"].values())
    colors = ("#0072b2", "#2a7a38")
    for index, ((rgb, result), (map_ax, profile_ax)) in enumerate(zip(dataset, axes)):
        calibration = result["calibration"]
        scale = calibration["nm_per_pixel"]
        h, w, _ = rgb.shape
        sample = result["settings"]["sample"]
        signal = result["profiles"]["full"]
        x0, x1 = signal["columns_px"]
        map_ax.imshow(rgb, interpolation="none",
                      extent=(-0.5 * scale, (w - 0.5) * scale, (h - 0.5) * scale, -0.5 * scale))
        map_ax.add_patch(Rectangle(((x0 - 0.5) * scale, -0.5 * scale), (x1 - x0) * scale,
                                   h * scale, fill=False, ec="#f1d04f", linewidth=1.15))
        for band in signal["bands"]:
            lo, hi = band["edges_nm_from_image_top_pixel_center"]
            for edge in lo, hi:
                map_ax.hlines(edge, (x0 - .5) * scale, (x1 - .5) * scale,
                              colors="#fff3b1", linestyle="--", linewidth=0.83)
            map_ax.text((x1 + 9) * scale, (lo + hi) / 2, str(band["band_from_image_top"]),
                        color="white", va="center", fontsize=9)
        map_ax.set_title(f"{sample}  |  Al EDS export and averaged strip", loc="left")
        map_ax.set(xlabel="Image x (nm)", ylabel="Image depth from top (nm)", ylim=(y_max, 0))
        depth = np.arange(h) * scale
        for name, shade in (("valley", "#eef0f2"), ("peak", "#fff5d7")):
            for window_index, (start, stop) in enumerate(result["settings"][f"{name}_windows"]):
                profile_ax.axhspan((start - 0.5) * scale, (stop - 0.5) * scale,
                                   color=shade, lw=0, zorder=0,
                                   label=f"{name} window" if window_index == 0 else None)
        for label, line_style in (("left", ":"), ("right", "--")):
            profile_ax.plot(result["profiles"][label]["signal_by_row"], depth,
                            color="#828893", ls=line_style, lw=0.85, alpha=0.75, label=label + " half")
        profile_ax.plot(signal["signal_by_row"], depth, color=colors[index],
                        lw=1.45, label="full strip")
        seen_valleys = set()
        for band in signal["bands"]:
            lo, hi = band["edges_nm_from_image_top_pixel_center"]
            threshold = band["half_height_level"]
            profile_ax.vlines(threshold, lo, hi, color="#b15427", lw=1.5)
            profile_ax.scatter([threshold, threshold], [lo, hi], color="#b15427", s=15, zorder=4)
            profile_ax.scatter(band["peak_level"], band["peak_row_px"] * scale,
                               color=colors[index], s=16, zorder=4)
            for val, row in zip(band["valley_levels"], band["valley_rows_px"]):
                if row not in seen_valleys:
                    seen_valleys.add(row)
                    profile_ax.scatter(val, row * scale, facecolors="white",
                                       edgecolors="#4d5563", s=16, zorder=4)
            profile_ax.annotate(f"{band['apparent_fwhm_nm']:.2f} nm",
                                (threshold, (lo + hi) / 2), xytext=(6, 0),
                                textcoords="offset points", va="center", fontsize=9,
                                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82})
        profile_ax.set_title(f"{sample}  |  Row means and half-height widths", loc="left")
        profile_ax.set(xlabel=f"{result['channel_name'].capitalize()} JPEG channel level (0–255)",
                       ylim=(y_max, 0), xlim=(0, x_signal_max))
        profile_ax.grid(alpha=0.19)
    handles, labels = axes[0, 1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=5, fontsize=9, frameon=False)
    fig.suptitle("Apparent Al-rich band widths from cross-sectional EDS images", fontsize=15)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=175)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("map_1541", type=Path)
    parser.add_argument("map_1542", type=Path)
    args = parser.parse_args()
    directory = Path(__file__).resolve().parent
    dataset = [analyze(path, settings) for path, settings in
               zip((args.map_1541, args.map_1542), SETTINGS)]
    plot(dataset, directory / "visualize" / "al_band_widths.png")
    record = {
        "method": {
            "units": "nm and zero-based image pixels",
            "interval_convention": "[start, stop), pixel centers at integer coordinates",
            "profiles": "Arithmetic mean across the indicated columns of each image row.",
            "baseline": "Mean of the two adjacent window minima for each band.",
            "half_height": "Baseline + half the difference between peak and baseline.",
            "edge_rule": "Nearest threshold crossing on each side of the chosen peak, linearly interpolated.",
            "center": "Midpoint of the two half-height crossings.",
            "smoothing": False, "normalization": False, "clipping": False, "fit": False,
            "spatial_response_correction": False, "tilt_correction": False,
            "intensity_calibration": False, "assumes_square_pixels": True,
        },
        "samples": [result for _, result in dataset],
    }
    (directory / "measurement.json").write_text(
        json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )
    for _, result in dataset:
        print(result["settings"]["sample"], result["calibration"], result["summary"])
        print({label: [round(band["apparent_fwhm_nm"], 3) for band in entry["bands"]]
               for label, entry in result["profiles"].items()})


if __name__ == "__main__":
    main()

