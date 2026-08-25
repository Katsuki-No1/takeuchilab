from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tlab_analysis import trpl


def load_script_module() -> types.ModuleType:
    script_path = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "Plot_trpl_background_diagnostics.py"
    )
    spec = importlib.util.spec_from_file_location(
        "Plot_trpl_background_diagnostics", script_path
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def synthetic_data() -> trpl.TRPLData:
    times = np.arange(5, dtype=float)
    wavelengths = np.array([100.0, 101.0])
    image = np.array(
        [
            [10.0, 10.0],
            [11.0, 11.0],
            [15.0, 15.0],
            [25.0, 25.0],
            [12.0, 13.0],
        ]
    )
    return trpl.TRPLData(
        pd.DataFrame(
            {
                "time": np.repeat(times, len(wavelengths)),
                "wavelength": np.tile(wavelengths, len(times)),
                "intensity": image.ravel(),
            }
        )
    )


def test_build_table_marks_exact_background_points_and_peak(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = load_script_module()
    monkeypatch.setattr(module.trpl, "read_file", lambda _: synthetic_data())
    monkeypatch.setattr(
        module,
        "parse_filename_metadata",
        lambda _: types.SimpleNamespace(temperature_K=10.0),
    )

    actual = module.build_background_diagnostic_table(
        [Path("sample_10K.img")],
        background_start=0.0,
        background_end=1.0,
    )

    assert actual["raw_wavelength_sum"].to_list() == [
        20.0,
        22.0,
        30.0,
        50.0,
        25.0,
    ]
    assert actual["is_background_point"].to_list() == [
        True,
        True,
        False,
        False,
        False,
    ]
    assert actual["background_mean"].unique().tolist() == [21.0]
    assert actual["background_std"].unique().tolist() == [1.0]
    assert actual["is_peak_point"].to_list() == [
        False,
        False,
        False,
        True,
        False,
    ]
    assert actual["peak_time"].unique().tolist() == [3.0]


def test_build_table_rejects_invalid_background_range() -> None:
    module = load_script_module()

    with pytest.raises(ValueError, match="finite and increasing"):
        module.build_background_diagnostic_table(
            [Path("sample_10K.img")],
            background_start=1.0,
            background_end=1.0,
        )


def test_write_outputs_creates_csv_and_png(tmp_path: Path) -> None:
    module = load_script_module()
    table = pd.DataFrame(
        {
            "source_file": ["sample_10K.img"] * 5,
            "temperature_K": [10.0] * 5,
            "time": np.arange(5, dtype=float),
            "raw_wavelength_sum": [20.0, 22.0, 30.0, 50.0, 25.0],
            "background_corrected_wavelength_sum": [-1.0, 1.0, 9.0, 29.0, 4.0],
            "background_mean": [21.0] * 5,
            "background_std": [1.0] * 5,
            "background_lower_3sigma": [18.0] * 5,
            "background_upper_3sigma": [24.0] * 5,
            "is_background_point": [True, True, False, False, False],
            "is_peak_point": [False, False, False, True, False],
            "peak_time": [3.0] * 5,
            "background_start": [0.0] * 5,
            "background_end": [1.0] * 5,
        }
    )
    output_csv = tmp_path / "nested" / "background.csv"
    output_png = tmp_path / "nested" / "background.png"

    module.write_background_diagnostic_outputs(table, output_csv, output_png)

    pd.testing.assert_frame_equal(pd.read_csv(output_csv), table)
    assert output_png.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert output_png.stat().st_size > 10_000
