from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import pandas as pd
import pytest


def load_script_module() -> types.ModuleType:
    script_path = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "Plot_integral_comparison.py"
    )
    spec = importlib.util.spec_from_file_location(
        "Plot_integral_comparison", script_path
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def raw_table() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "temperature_K": [20.0, 10.0],
            "integrated_emission_intensity": [5.0, 10.0],
            "normalized_integrated_emission_intensity": [0.5, 1.0],
        }
    )


def gaussian_table() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "temperature_K": [10.0, 20.0],
            "gaussian_sum_integral_counts_nm": [100.0, 25.0],
            "normalized_gaussian_sum_integral": [1.0, 0.25],
        }
    )


def test_build_plot_table_joins_and_orders_temperature_series() -> None:
    module = load_script_module()

    actual = module.build_plot_table(raw_table(), gaussian_table())

    expected = pd.DataFrame(
        {
            "temperature_K": [10.0, 20.0],
            "raw_integrated_emission_intensity": [10.0, 5.0],
            "gaussian_integral_counts_nm": [100.0, 25.0],
            "raw_normalized_integrated_intensity": [1.0, 0.5],
            "gaussian_normalized_integrated_intensity": [1.0, 0.25],
        }
    )
    pd.testing.assert_frame_equal(actual, expected)


def test_build_plot_table_requires_identical_temperatures() -> None:
    module = load_script_module()
    gaussian = gaussian_table().query("temperature_K == 10")

    with pytest.raises(ValueError, match="identical temperatures"):
        module.build_plot_table(raw_table(), gaussian)


def test_build_plot_table_rejects_nonpositive_normalized_values() -> None:
    module = load_script_module()
    raw = raw_table()
    raw.loc[0, "normalized_integrated_emission_intensity"] = 0.0

    with pytest.raises(ValueError, match="positive for a log axis"):
        module.build_plot_table(raw, gaussian_table())


def test_write_plot_outputs_creates_csv_and_png(tmp_path: Path) -> None:
    module = load_script_module()
    table = module.build_plot_table(raw_table(), gaussian_table())
    output_csv = tmp_path / "nested" / "comparison.csv"
    output_png = tmp_path / "nested" / "comparison.png"

    module.write_plot_outputs(table, output_csv, output_png)

    pd.testing.assert_frame_equal(pd.read_csv(output_csv), table)
    assert output_png.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert output_png.stat().st_size > 10_000
