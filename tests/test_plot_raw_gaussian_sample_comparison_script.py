from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import integrate


def load_script_module() -> types.ModuleType:
    script_path = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "Plot_raw_gaussian_sample_comparison.py"
    )
    spec = importlib.util.spec_from_file_location(
        "Plot_raw_gaussian_sample_comparison", script_path
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_fit_double_gaussian_integral_recovers_synthetic_curve() -> None:
    module = load_script_module()
    wavelength = np.linspace(450.0, 600.0, 500)
    intensity = module.double_gaussian(
        wavelength,
        100.0,
        490.0,
        8.0,
        60.0,
        540.0,
        12.0,
    )

    actual = module.fit_double_gaussian_integral(wavelength, intensity)

    expected_measured = integrate.trapezoid(intensity, wavelength)
    expected_full = np.sqrt(2.0 * np.pi) * (
        100.0 * 8.0 + 60.0 * 12.0
    )
    assert np.isclose(
        actual["gaussian_integral_counts_nm"],
        expected_measured,
        rtol=1e-5,
    )
    assert np.isclose(
        actual["gaussian_full_integral_counts_nm"],
        expected_full,
        rtol=1e-5,
    )
    assert actual["gaussian_fit_r_squared"] > 0.999999


def test_write_raw_gaussian_comparison_outputs_creates_csv_and_png(
    tmp_path: Path,
) -> None:
    module = load_script_module()
    table = pd.DataFrame(
        {
            "sample_id": ["A", "A", "B", "B"],
            "temperature_K": [10.0, 20.0, 10.0, 20.0],
            "normalized_raw_total_emission": [1.0, 0.5, 1.0, 0.4],
            "normalized_gaussian_integral": [1.0, 0.6, 1.0, 0.3],
        }
    )
    output_csv = tmp_path / "nested" / "comparison.csv"
    output_png = tmp_path / "nested" / "comparison.png"

    module.write_raw_gaussian_comparison_outputs(
        table,
        output_csv,
        output_png,
    )

    pd.testing.assert_frame_equal(pd.read_csv(output_csv), table)
    assert output_png.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert output_png.stat().st_size > 10_000
