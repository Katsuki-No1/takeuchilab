from __future__ import annotations

import argparse
import math
import re
import typing as t
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy import integrate

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EXCEL = (
    ROOT
    / "data"
    / "2026"
    / "2026-07-27-1541"
    / "温度依存性"
    / "h-analysis_1541(温度依存)_kimura.xlsx"
)
DEFAULT_OUTPUT_CSV = (
    ROOT / "results" / "gaussian_integrated_emission_1541.csv"
)

MAIN_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
REL_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
PKG_REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"
NS = {"main": MAIN_NS, "rel": REL_NS, "pkgrel": PKG_REL_NS}


@dataclass(frozen=True)
class GaussianCurveIntegral:
    """Integrated intensities from one h-analysis worksheet."""

    sheet: str
    excitation_mW: float
    temperature_K: float
    wavelength_min_nm: float
    wavelength_max_nm: float
    wavelength_pixel_count: int
    gaussian1_integral_counts_nm: float
    gaussian2_integral_counts_nm: float
    gaussian_sum_integral_counts_nm: float
    gaussian1_pixel_sum_counts: float
    gaussian2_pixel_sum_counts: float
    gaussian_sum_pixel_sum_counts: float
    gaussian1_full_integral_counts_nm: float
    gaussian2_full_integral_counts_nm: float
    gaussian_sum_full_integral_counts_nm: float

    @property
    def measured_range_fraction(self) -> float:
        """Fraction of the analytical full area captured by the worksheet."""
        return (
            self.gaussian_sum_integral_counts_nm
            / self.gaussian_sum_full_integral_counts_nm
        )


def temperature_from_sheet_name(sheet_name: str) -> float:
    match = re.search(r"(?<![0-9.])([0-9]+(?:\.[0-9]+)?)K(?![A-Za-z])", sheet_name)
    if match is None:
        raise ValueError(f"Temperature was not found in sheet name: {sheet_name}")
    return float(match.group(1))


def excitation_from_sheet_name(sheet_name: str) -> float:
    match = re.search(
        r"(?<![0-9.])([0-9]+(?:\.[0-9]+)?)mW(?![A-Za-z])",
        sheet_name,
    )
    if match is None:
        raise ValueError(f"Excitation power was not found in sheet name: {sheet_name}")
    return float(match.group(1))


def sample_id_from_workbook(excel_path: Path) -> str | None:
    match = re.search(r"(?<![0-9])([0-9]{4})(?![0-9])", excel_path.stem)
    return match.group(1) if match is not None else None


def integrate_gaussian_sheet(
    sheet_name: str,
    cells: dict[str, str],
) -> GaussianCurveIntegral:
    """Integrate B/E/F/G curve columns and the analytical Gaussian models."""
    row_numbers = sorted(
        {
            int(match.group(1))
            for reference in cells
            if (match := re.fullmatch(r"B([0-9]+)", reference)) is not None
        }
    )
    rows: list[tuple[float, float, float, float]] = []
    for row in row_numbers:
        references = [f"{column}{row}" for column in "BEFG"]
        if not all(reference in cells for reference in references):
            continue
        try:
            rows.append(
                (
                    float(cells[references[0]]),
                    float(cells[references[1]]),
                    float(cells[references[2]]),
                    float(cells[references[3]]),
                )
            )
        except ValueError:
            continue

    if len(rows) < 2:
        raise ValueError(
            f"Sheet {sheet_name!r} must contain at least two numeric B/E/F/G rows."
        )

    curves = np.asarray(rows, dtype=np.float64)
    wavelength, gaussian1, gaussian2, gaussian_sum = curves.T
    if not np.all(np.isfinite(curves)):
        raise ValueError(f"Sheet {sheet_name!r} contains non-finite curve values.")
    if np.any(np.diff(wavelength) <= 0):
        raise ValueError(
            f"Sheet {sheet_name!r} wavelength values must be strictly increasing."
        )
    if not np.allclose(
        gaussian_sum,
        gaussian1 + gaussian2,
        rtol=1e-10,
        atol=1e-8,
    ):
        raise ValueError(f"Sheet {sheet_name!r} G column is not equal to E + F.")

    amplitude1 = _required_float(cells, "I3", sheet_name)
    sigma1 = _required_float(cells, "K3", sheet_name)
    amplitude2 = _required_float(cells, "N3", sheet_name)
    sigma2 = _required_float(cells, "P3", sheet_name)
    finesse = _required_float(cells, "S3", sheet_name)
    denominator = 0.5 + finesse / 2.0
    if sigma1 <= 0 or sigma2 <= 0:
        raise ValueError(f"Sheet {sheet_name!r} Gaussian sigma must be positive.")
    if denominator <= 0:
        raise ValueError(
            f"Sheet {sheet_name!r} Gaussian correction denominator must be positive."
        )

    full_factor = math.sqrt(2.0 * math.pi) / denominator
    gaussian1_full_integral = amplitude1 * sigma1 * full_factor
    gaussian2_full_integral = amplitude2 * sigma2 * full_factor

    return GaussianCurveIntegral(
        sheet=sheet_name,
        excitation_mW=excitation_from_sheet_name(sheet_name),
        temperature_K=temperature_from_sheet_name(sheet_name),
        wavelength_min_nm=float(wavelength[0]),
        wavelength_max_nm=float(wavelength[-1]),
        wavelength_pixel_count=len(wavelength),
        gaussian1_integral_counts_nm=float(
            integrate.trapezoid(gaussian1, wavelength)
        ),
        gaussian2_integral_counts_nm=float(
            integrate.trapezoid(gaussian2, wavelength)
        ),
        gaussian_sum_integral_counts_nm=float(
            integrate.trapezoid(gaussian_sum, wavelength)
        ),
        gaussian1_pixel_sum_counts=float(gaussian1.sum()),
        gaussian2_pixel_sum_counts=float(gaussian2.sum()),
        gaussian_sum_pixel_sum_counts=float(gaussian_sum.sum()),
        gaussian1_full_integral_counts_nm=gaussian1_full_integral,
        gaussian2_full_integral_counts_nm=gaussian2_full_integral,
        gaussian_sum_full_integral_counts_nm=(
            gaussian1_full_integral + gaussian2_full_integral
        ),
    )


def read_integrals_from_excel(excel_path: Path) -> list[GaussianCurveIntegral]:
    """Read every temperature worksheet from an h-analysis workbook."""
    workbook = _read_workbook(excel_path)
    integrals: list[GaussianCurveIntegral] = []
    for sheet_name, cells in workbook.items():
        if re.search(r"[0-9]+(?:\.[0-9]+)?K", sheet_name) is None:
            continue
        integrals.append(integrate_gaussian_sheet(sheet_name, cells))
    if not integrals:
        raise ValueError(f"No temperature h-analysis sheets found: {excel_path}")
    return sorted(integrals, key=lambda item: item.temperature_K)


def build_result_table(
    integrals: list[GaussianCurveIntegral],
    excel_path: Path,
    reference_sheet: str | None = None,
    reference_temperature: float | None = None,
) -> pd.DataFrame:
    """Build a comparison table with optional reference normalization."""
    if not integrals:
        raise ValueError("No Gaussian integral data was provided.")

    sample_id = sample_id_from_workbook(excel_path)
    rows = [
        {
            "workbook": str(excel_path),
            "sheet": item.sheet,
            "sample_id": sample_id,
            "excitation_mW": item.excitation_mW,
            "temperature_K": item.temperature_K,
            "wavelength_min_nm": item.wavelength_min_nm,
            "wavelength_max_nm": item.wavelength_max_nm,
            "wavelength_pixel_count": item.wavelength_pixel_count,
            "gaussian1_integral_counts_nm": item.gaussian1_integral_counts_nm,
            "gaussian2_integral_counts_nm": item.gaussian2_integral_counts_nm,
            "gaussian_sum_integral_counts_nm": (
                item.gaussian_sum_integral_counts_nm
            ),
            "gaussian1_pixel_sum_counts": item.gaussian1_pixel_sum_counts,
            "gaussian2_pixel_sum_counts": item.gaussian2_pixel_sum_counts,
            "gaussian_sum_pixel_sum_counts": item.gaussian_sum_pixel_sum_counts,
            "gaussian1_full_integral_counts_nm": (
                item.gaussian1_full_integral_counts_nm
            ),
            "gaussian2_full_integral_counts_nm": (
                item.gaussian2_full_integral_counts_nm
            ),
            "gaussian_sum_full_integral_counts_nm": (
                item.gaussian_sum_full_integral_counts_nm
            ),
            "measured_range_fraction": item.measured_range_fraction,
            "normalized_gaussian_sum_integral": None,
            "normalized_gaussian_sum_pixel_sum": None,
            "normalized_gaussian_sum_full_integral": None,
            "normalization_reference_sheet": None,
        }
        for item in integrals
    ]
    table = pd.DataFrame(rows).sort_values("temperature_K").reset_index(drop=True)

    reference = _reference_row(table, reference_sheet, reference_temperature)
    if reference is not None:
        reference_name = str(reference["sheet"])
        normalizations = {
            "normalized_gaussian_sum_integral": "gaussian_sum_integral_counts_nm",
            "normalized_gaussian_sum_pixel_sum": "gaussian_sum_pixel_sum_counts",
            "normalized_gaussian_sum_full_integral": (
                "gaussian_sum_full_integral_counts_nm"
            ),
        }
        for output_column, value_column in normalizations.items():
            reference_value = t.cast(float, reference[value_column])
            if reference_value == 0:
                raise ValueError(
                    f"Reference value is zero for column {value_column}: "
                    f"{reference_name}"
                )
            table[output_column] = table[value_column] / reference_value
        table["normalization_reference_sheet"] = reference_name

    return table


def write_result_table(table: pd.DataFrame, output_csv: Path) -> None:
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output_csv, index=False)


def _reference_row(
    table: pd.DataFrame,
    reference_sheet: str | None,
    reference_temperature: float | None,
) -> pd.Series[t.Any] | None:
    if reference_sheet is not None:
        matches = table[table["sheet"] == reference_sheet]
        if matches.empty:
            raise ValueError(f"Reference sheet was not found: {reference_sheet}")
    elif reference_temperature is not None:
        matches = table[table["temperature_K"] == reference_temperature]
        if matches.empty:
            raise ValueError(
                f"Reference temperature was not found: {reference_temperature}"
            )
        if len(matches) > 1:
            raise ValueError(
                f"Reference temperature is ambiguous: {reference_temperature}"
            )
    else:
        return None
    return matches.iloc[0]


def _required_float(cells: dict[str, str], cell: str, sheet_name: str) -> float:
    if cell not in cells:
        raise ValueError(f"Missing parameter at {sheet_name}!{cell}")
    try:
        value = float(cells[cell])
    except ValueError as error:
        raise ValueError(f"Non-numeric parameter at {sheet_name}!{cell}") from error
    if not math.isfinite(value):
        raise ValueError(f"Non-finite parameter at {sheet_name}!{cell}")
    return value


def _read_workbook(excel_path: Path) -> dict[str, dict[str, str]]:
    with ZipFile(excel_path) as xlsx:
        shared_strings = _read_shared_strings(xlsx)
        sheet_targets = _read_sheet_targets(xlsx)
        return {
            sheet_name: _read_sheet_cells(xlsx, target, shared_strings)
            for sheet_name, target in sheet_targets
        }


def _read_shared_strings(xlsx: ZipFile) -> list[str]:
    if "xl/sharedStrings.xml" not in xlsx.namelist():
        return []
    root = ET.fromstring(xlsx.read("xl/sharedStrings.xml"))
    return [
        "".join(text.text or "" for text in item.iter(f"{{{MAIN_NS}}}t"))
        for item in root.findall("main:si", NS)
    ]


def _read_sheet_targets(xlsx: ZipFile) -> list[tuple[str, str]]:
    workbook = ET.fromstring(xlsx.read("xl/workbook.xml"))
    relationships = ET.fromstring(xlsx.read("xl/_rels/workbook.xml.rels"))
    targets = {
        relationship.attrib["Id"]: relationship.attrib["Target"]
        for relationship in relationships.findall("pkgrel:Relationship", NS)
    }
    sheets = workbook.find("main:sheets", NS)
    if sheets is None:
        raise ValueError("No sheets were found in the workbook.")

    result: list[tuple[str, str]] = []
    for sheet in sheets:
        relationship_id = sheet.attrib[f"{{{REL_NS}}}id"]
        target = targets[relationship_id].lstrip("/")
        if not target.startswith("xl/"):
            target = f"xl/{target}"
        result.append((sheet.attrib["name"], target))
    return result


def _read_sheet_cells(
    xlsx: ZipFile,
    target: str,
    shared_strings: list[str],
) -> dict[str, str]:
    root = ET.fromstring(xlsx.read(target))
    cells: dict[str, str] = {}
    for cell in root.findall(".//main:c", NS):
        reference = cell.attrib.get("r")
        if reference is None:
            continue
        value = _cell_value(cell, shared_strings)
        if value is not None:
            cells[reference] = value
    return cells


def _cell_value(cell: ET.Element, shared_strings: list[str]) -> str | None:
    cell_type = cell.attrib.get("t")
    if cell_type == "inlineStr":
        inline = cell.find("main:is", NS)
        if inline is None:
            return None
        return "".join(text.text or "" for text in inline.iter(f"{{{MAIN_NS}}}t"))

    value = cell.find("main:v", NS)
    if value is None or value.text is None:
        return None
    if cell_type == "s":
        return shared_strings[int(value.text)]
    return value.text


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Integrate the E/F Gaussian components and their G-column sum "
            "from an h-analysis Excel workbook."
        )
    )
    parser.add_argument(
        "excel",
        type=Path,
        nargs="?",
        default=DEFAULT_EXCEL,
        help="Input h-analysis .xlsx workbook.",
    )
    reference = parser.add_mutually_exclusive_group()
    reference.add_argument(
        "--reference-sheet",
        help="Optional worksheet used as the normalization reference.",
    )
    reference.add_argument(
        "--reference-temperature",
        type=float,
        help="Optional temperature in K used as the normalization reference.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=DEFAULT_OUTPUT_CSV,
        help="Destination for the Gaussian integral comparison table.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    integrals = read_integrals_from_excel(args.excel)
    table = build_result_table(
        integrals,
        args.excel,
        reference_sheet=args.reference_sheet,
        reference_temperature=args.reference_temperature,
    )
    write_result_table(table, args.output_csv)
    print(f"analyzed sheets: {len(table)}")
    print(f"output: {args.output_csv}")


if __name__ == "__main__":
    main()
