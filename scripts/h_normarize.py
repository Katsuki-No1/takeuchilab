from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tlab_analysis import trpl  # noqa: E402


DEFAULT_INPUT_DIR = ROOT / "data" / "2026" / "1542温度依存性"
DEFAULT_OUTPUT_DIR = ROOT / "data" / "2026" / "1542温度依存性_h_normalized"


def load_h_figure(filepath: Path) -> pd.DataFrame:
    """Load an img file and return h-figure data: wavelength and intensity."""
    return trpl.read_file(filepath).aggregate_along_time()[["wavelength", "intensity"]]


def reference_peak_intensity(reference: Path) -> float:
    peak = float(load_h_figure(reference)["intensity"].max())
    if peak == 0:
        raise ValueError(f"Reference peak intensity is zero: {reference}")
    return peak


def normalize_h_figure(filepath: Path, norm_value: float) -> pd.DataFrame:
    h_figure = load_h_figure(filepath)
    normalized = h_figure.copy()
    normalized["wavelength"] = normalized["wavelength"] * 4
    normalized["intensity"] = normalized["intensity"] / norm_value
    return normalized


def output_path(input_file: Path, output_dir: Path) -> Path:
    return output_dir / f"{input_file.stem}_h_normalized.csv"


def collect_input_files(input_dir: Path) -> list[Path]:
    return sorted(
        path
        for path in input_dir.glob("*.img")
        if path.is_file() and not path.name.endswith(":Zone.Identifier")
    )


def normalize_files(
    reference: Path,
    input_files: list[Path],
    output_dir: Path,
) -> list[Path]:
    norm_value = reference_peak_intensity(reference)
    output_dir.mkdir(parents=True, exist_ok=True)

    written: list[Path] = []
    for input_file in input_files:
        normalized = normalize_h_figure(input_file, norm_value)
        destination = output_path(input_file, output_dir)
        normalized.to_csv(destination, index=False)
        written.append(destination)
    return written


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Normalize h-figure intensity by the peak intensity of a reference "
            "file, and multiply wavelength by 4."
        )
    )
    parser.add_argument(
        "--reference",
        type=Path,
        required=True,
        help="Reference .img file. Its h-figure peak intensity is treated as 1.",
    )
    parser.add_argument(
        "input_files",
        type=Path,
        nargs="*",
        help=(
            "Input .img files. If omitted, all .img files in "
            f"{DEFAULT_INPUT_DIR} are processed."
        ),
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help="Directory used when input_files are omitted.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for normalized CSV files.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    reference = args.reference
    input_files = args.input_files or collect_input_files(args.input_dir)
    if not input_files:
        raise ValueError(f"No input .img files found: {args.input_dir}")

    written = normalize_files(reference, input_files, args.output_dir)
    norm_value = reference_peak_intensity(reference)
    print(f"reference: {reference}")
    print(f"normalization value: {norm_value}")
    print(f"written files: {len(written)}")
    for path in written:
        print(path)


if __name__ == "__main__":
    main()
