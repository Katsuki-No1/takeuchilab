from __future__ import annotations

import dataclasses
import importlib.util
import math
import sys
import types
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
import pytest


def load_script_module() -> types.ModuleType:
    script_path = (
        Path(__file__).resolve().parents[1] / "scripts" / "Gaussian_integral.py"
    )
    spec = importlib.util.spec_from_file_location("Gaussian_integral", script_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def gaussian_cells() -> dict[str, str]:
    return {
        "B2": "nm",
        "B3": "0.0",
        "E3": "1.0",
        "F3": "2.0",
        "G3": "3.0",
        "I3": "2.0",
        "K3": "3.0",
        "N3": "4.0",
        "P3": "5.0",
        "S3": "0.2",
        "B4": "1.0",
        "E4": "3.0",
        "F4": "4.0",
        "G4": "7.0",
    }


def test_integrate_gaussian_sheet_calculates_each_component_and_sum() -> None:
    module = load_script_module()

    actual = module.integrate_gaussian_sheet("1mW_10K", gaussian_cells())

    full_factor = math.sqrt(2 * math.pi) / 0.6
    assert actual.temperature_K == 10.0
    assert actual.excitation_mW == 1.0
    assert actual.wavelength_min_nm == 0.0
    assert actual.wavelength_max_nm == 1.0
    assert actual.wavelength_pixel_count == 2
    assert actual.gaussian1_integral_counts_nm == pytest.approx(2.0)
    assert actual.gaussian2_integral_counts_nm == pytest.approx(3.0)
    assert actual.gaussian_sum_integral_counts_nm == pytest.approx(5.0)
    assert actual.gaussian1_pixel_sum_counts == pytest.approx(4.0)
    assert actual.gaussian2_pixel_sum_counts == pytest.approx(6.0)
    assert actual.gaussian_sum_pixel_sum_counts == pytest.approx(10.0)
    assert actual.gaussian1_full_integral_counts_nm == pytest.approx(
        2.0 * 3.0 * full_factor
    )
    assert actual.gaussian2_full_integral_counts_nm == pytest.approx(
        4.0 * 5.0 * full_factor
    )


def test_integrate_gaussian_sheet_requires_g_to_equal_e_plus_f() -> None:
    module = load_script_module()
    cells = gaussian_cells()
    cells["G4"] = "8.0"

    with pytest.raises(ValueError, match=r"G column is not equal to E \+ F"):
        module.integrate_gaussian_sheet("1mW_10K", cells)


def test_build_result_table_normalizes_all_comparison_metrics() -> None:
    module = load_script_module()
    first = module.integrate_gaussian_sheet("1mW_10K", gaussian_cells())
    second = dataclasses.replace(
        first,
        sheet="1mW_20K",
        temperature_K=20.0,
        gaussian1_integral_counts_nm=4.0,
        gaussian2_integral_counts_nm=6.0,
        gaussian_sum_integral_counts_nm=10.0,
        gaussian1_pixel_sum_counts=8.0,
        gaussian2_pixel_sum_counts=12.0,
        gaussian_sum_pixel_sum_counts=20.0,
        gaussian1_full_integral_counts_nm=(
            2.0 * first.gaussian1_full_integral_counts_nm
        ),
        gaussian2_full_integral_counts_nm=(
            2.0 * first.gaussian2_full_integral_counts_nm
        ),
        gaussian_sum_full_integral_counts_nm=(
            2.0 * first.gaussian_sum_full_integral_counts_nm
        ),
    )

    actual = module.build_result_table(
        [second, first],
        Path("h-analysis_1541.xlsx"),
        reference_temperature=10.0,
    )

    assert actual["temperature_K"].to_list() == [10.0, 20.0]
    assert actual["sample_id"].to_list() == ["1541", "1541"]
    assert actual["normalized_gaussian_sum_integral"].to_list() == [1.0, 2.0]
    assert actual["normalized_gaussian_sum_pixel_sum"].to_list() == [1.0, 2.0]
    assert actual["normalized_gaussian_sum_full_integral"].to_list() == [1.0, 2.0]
    assert actual["normalization_reference_sheet"].to_list() == [
        "1mW_10K",
        "1mW_10K",
    ]


def test_read_integrals_from_minimal_excel(tmp_path: Path) -> None:
    module = load_script_module()
    excel_path = tmp_path / "h-analysis_1541.xlsx"
    _write_minimal_excel(excel_path)

    actual = module.read_integrals_from_excel(excel_path)

    assert len(actual) == 1
    assert actual[0].sheet == "1mW_10K"
    assert actual[0].gaussian_sum_integral_counts_nm == pytest.approx(5.0)


def test_write_result_table_creates_parent_directory(tmp_path: Path) -> None:
    module = load_script_module()
    table = pd.DataFrame({"gaussian_sum_integral_counts_nm": [5.0]})
    output = tmp_path / "nested" / "gaussian.csv"

    module.write_result_table(table, output)

    pd.testing.assert_frame_equal(pd.read_csv(output), table)


def _write_minimal_excel(excel_path: Path) -> None:
    main_ns = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    rel_ns = (
        "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    )
    package_ns = "http://schemas.openxmlformats.org/package/2006/relationships"
    workbook = f"""\
<workbook xmlns="{main_ns}" xmlns:r="{rel_ns}">
  <sheets>
    <sheet name="1mW_10K" sheetId="1" r:id="rId1"/>
  </sheets>
</workbook>
"""
    relationships = f"""\
<Relationships xmlns="{package_ns}">
  <Relationship Id="rId1" Target="worksheets/sheet1.xml"/>
</Relationships>
"""
    row3 = "".join(
        f'<c r="{reference}"><v>{value}</v></c>'
        for reference, value in gaussian_cells().items()
        if reference.endswith("3")
    )
    row4 = "".join(
        f'<c r="{reference}"><v>{value}</v></c>'
        for reference, value in gaussian_cells().items()
        if reference.endswith("4")
    )
    worksheet = f"""\
<worksheet xmlns="{main_ns}">
  <sheetData>
    <row r="3">{row3}</row>
    <row r="4">{row4}</row>
  </sheetData>
</worksheet>
"""
    with ZipFile(excel_path, "w") as xlsx:
        xlsx.writestr("xl/workbook.xml", workbook)
        xlsx.writestr("xl/_rels/workbook.xml.rels", relationships)
        xlsx.writestr("xl/worksheets/sheet1.xml", worksheet)
