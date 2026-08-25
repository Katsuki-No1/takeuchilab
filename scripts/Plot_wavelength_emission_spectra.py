from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = Path(__file__).resolve().parent
SRC = ROOT / "src"
for import_path in (SCRIPTS_DIR, SRC):
    if str(import_path) not in sys.path:
        sys.path.insert(0, str(import_path))

from Integral import AnalysisConditions, analyze_file, collect_input_files  # noqa: E402
from tlab_analysis import trpl  # noqa: E402


PEAK_SPECTRUM = "background_corrected_peak_spectrum"
TIME_INTEGRATED_SPECTRUM = "post_peak_time_integrated_spectrum"
DEFAULT_DATA_DIR = (
    ROOT / "data" / "2026" / "2026-07-27-1541" / "温度依存性"
)
DEFAULT_OUTPUT_DIR = ROOT / "results" / "2026" / "2026-07-27-1541"
DEFAULT_OUTPUT_CSV = DEFAULT_OUTPUT_DIR / "wavelength_emission_spectra_plot.csv"
DEFAULT_OUTPUT_PNG = DEFAULT_OUTPUT_DIR / "wavelength_emission_spectra.png"


def build_wavelength_spectra_table(
    input_files: list[Path],
    conditions: AnalysisConditions,
    wavelength_scale: float = 4.0,
) -> pd.DataFrame:
    """Build peak and post-peak time-integrated spectra from raw TRPL images."""
    if not input_files:
        raise ValueError("No raw .img files were provided.")
    if not np.isfinite(wavelength_scale) or wavelength_scale <= 0:
        raise ValueError("wavelength_scale must be finite and positive.")

    tables: list[pd.DataFrame] = []
    for filepath in input_files:
        metadata, result = analyze_file(filepath, conditions)
        if metadata.temperature_K is None:
            raise ValueError(f"Temperature was not found in filename: {filepath}")
        sample_id = getattr(metadata, "sample_id", None) or filepath.stem.split(
            "_", maxsplit=1
        )[0]

        data = trpl.read_file(filepath)
        times = np.sort(data.time.unique()).astype(np.float64)
        wavelengths = (
            np.sort(data.wavelength.unique()).astype(np.float64)
            * wavelength_scale
        )
        image = data.to_streak_image().astype(np.float64)
        background_mask = (times >= conditions.background_start) & (
            times <= conditions.background_end
        )
        if int(background_mask.sum()) < 2:
            raise ValueError(
                f"Background range contains fewer than two time points: {filepath}"
            )
        background_mean = image[background_mask].mean(axis=0)
        corrected_image = image - background_mean
        peak_spectrum = np.maximum(corrected_image[result.peak_index], 0.0)
        time_integrated_spectrum = np.maximum(
            corrected_image[result.peak_index :].sum(axis=0),
            0.0,
        )

        common = {
            "source_file": str(filepath),
            "sample_id": sample_id,
            "temperature_K": metadata.temperature_K,
            "peak_time": result.peak_time,
            "background_start": conditions.background_start,
            "background_end": conditions.background_end,
            "wavelength_scale": wavelength_scale,
        }
        for spectrum_type, intensity, rule in (
            (
                PEAK_SPECTRUM,
                peak_spectrum,
                "max(raw_peak_pixel-tail_mean_per_wavelength,0)",
            ),
            (
                TIME_INTEGRATED_SPECTRUM,
                time_integrated_spectrum,
                "max(sum_post_peak(raw_pixel-tail_mean_per_wavelength),0)",
            ),
        ):
            spectrum = pd.DataFrame(
                {
                    "wavelength_nm": wavelengths,
                    "emission_amount": intensity,
                }
            )
            for column, value in common.items():
                spectrum[column] = value
            spectrum["spectrum_type"] = spectrum_type
            spectrum["calculation_rule"] = rule
            tables.append(spectrum)

    table = pd.concat(tables, ignore_index=True)
    table = table[
        [
            "source_file",
            "sample_id",
            "temperature_K",
            "spectrum_type",
            "wavelength_nm",
            "emission_amount",
            "peak_time",
            "background_start",
            "background_end",
            "wavelength_scale",
            "calculation_rule",
        ]
    ].sort_values(
        ["sample_id", "temperature_K", "spectrum_type", "wavelength_nm"],
        kind="stable",
    )
    numeric = table[
        [
            "temperature_K",
            "wavelength_nm",
            "emission_amount",
            "peak_time",
            "background_start",
            "background_end",
            "wavelength_scale",
        ]
    ].to_numpy(dtype=float)
    if not np.all(np.isfinite(numeric)):
        raise ValueError("Wavelength-spectrum data contain non-finite values.")
    if (table["emission_amount"] < 0).any():
        raise ValueError("Wavelength-spectrum emission must be non-negative.")
    return table.reset_index(drop=True)


def write_wavelength_spectra_outputs(
    table: pd.DataFrame,
    output_csv: Path,
    output_png: Path,
) -> None:
    """Write exact wavelength data and two spectral temperature panels."""
    required_columns = {
        "sample_id",
        "temperature_K",
        "spectrum_type",
        "wavelength_nm",
        "emission_amount",
        "background_start",
        "background_end",
    }
    if not required_columns.issubset(table.columns):
        raise ValueError("Wavelength-spectrum table is missing plot columns.")
    if table["sample_id"].nunique(dropna=False) != 1:
        raise ValueError("A wavelength-spectrum graph must contain one sample.")

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    output_png.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output_csv, index=False)

    figure, (peak_axis, integrated_axis) = plt.subplots(
        1,
        2,
        figsize=(13.0, 5.0),
        sharex=True,
    )
    temperatures = sorted(table["temperature_K"].unique())
    colors = plt.get_cmap("viridis")(
        np.linspace(0.05, 0.95, len(temperatures))
    )
    for temperature, color in zip(temperatures, colors, strict=True):
        measurement = table[table["temperature_K"] == temperature]
        peak = measurement[measurement["spectrum_type"] == PEAK_SPECTRUM]
        integrated = measurement[
            measurement["spectrum_type"] == TIME_INTEGRATED_SPECTRUM
        ]
        label = f"{temperature:g} K"
        peak_axis.plot(
            peak["wavelength_nm"],
            peak["emission_amount"],
            color=color,
            linewidth=1.2,
            label=label,
        )
        integrated_axis.plot(
            integrated["wavelength_nm"],
            integrated["emission_amount"],
            color=color,
            linewidth=1.2,
            label=label,
        )

    for axis in (peak_axis, integrated_axis):
        axis.set_yscale("symlog", linthresh=1.0)
        axis.set_xlabel("Wavelength (nm)")
        axis.grid(True, which="both", alpha=0.25)
    peak_axis.set_ylabel("Emission above tail background (counts)")
    peak_axis.set_title("Spectrum at the emission peak")
    integrated_axis.set_ylabel("Post-peak time-integrated emission (counts)")
    integrated_axis.set_title("Spectrum integrated over post-peak time")
    integrated_axis.legend(
        title="Temperature",
        bbox_to_anchor=(1.02, 1.0),
        loc="upper left",
    )

    sample_id = str(table["sample_id"].iloc[0])
    background_start = float(table["background_start"].iloc[0])
    background_end = float(table["background_end"].iloc[0])
    figure.suptitle(
        f"{sample_id}: wavelength-resolved TRPL emission"
        f" (tail background {background_start:g}–{background_end:g} ns)"
    )
    figure.tight_layout()
    figure.savefig(output_png, dpi=200, bbox_inches="tight")
    plt.close(figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Plot background-corrected peak and post-peak time-integrated "
            "wavelength spectra from a raw TRPL temperature series."
        )
    )
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--background-start", type=float, default=400.0)
    parser.add_argument("--background-end", type=float, default=490.0)
    parser.add_argument("--wavelength-scale", type=float, default=4.0)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT_CSV)
    parser.add_argument("--output-png", type=Path, default=DEFAULT_OUTPUT_PNG)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    conditions = AnalysisConditions(
        background_start=args.background_start,
        background_end=args.background_end,
        threshold_sigma=3.0,
        min_consecutive_pixels=3,
    )
    table = build_wavelength_spectra_table(
        collect_input_files(args.input_dir),
        conditions,
        wavelength_scale=args.wavelength_scale,
    )
    write_wavelength_spectra_outputs(table, args.output_csv, args.output_png)
    print(f"measurements: {table['source_file'].nunique()}")
    print(f"plot CSV: {args.output_csv}")
    print(f"graph: {args.output_png}")


if __name__ == "__main__":
    main()
