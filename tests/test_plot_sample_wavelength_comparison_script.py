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
        / "Plot_sample_wavelength_comparison.py"
    )
    spec = importlib.util.spec_from_file_location(
        "Plot_sample_wavelength_comparison", script_path
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def spectrum_table(
    sample_id: str,
    temperatures: list[float],
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for temperature in temperatures:
        for wavelength, intensity in ((400.0, 2.0), (404.0, 4.0)):
            rows.append(
                {
                    "source_file": f"{sample_id}_{temperature:g}K.img",
                    "sample_id": sample_id,
                    "temperature_K": temperature,
                    "spectrum_type": "background_corrected_peak_spectrum",
                    "wavelength_nm": wavelength,
                    "emission_amount": intensity,
                    "peak_time": 1.0,
                    "background_start": 400.0,
                    "background_end": 490.0,
                    "wavelength_scale": 4.0,
                    "calculation_rule": (
                        "max(raw_peak_pixel-tail_mean_per_wavelength,0)"
                    ),
                }
            )
    return pd.DataFrame(rows)


def test_build_sample_wavelength_comparison_table_normalizes_each_spectrum(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = load_script_module()

    def fake_build(
        input_files: list[Path],
        *_: object,
        **__: object,
    ) -> pd.DataFrame:
        sample_id = input_files[0].stem.split("_", maxsplit=1)[0]
        return spectrum_table(sample_id, [10.0, 50.0])

    monkeypatch.setattr(module, "build_wavelength_spectra_table", fake_build)
    actual = module.build_sample_wavelength_comparison_table(
        {
            "1537": [Path("1537_input.img")],
            "1541": [Path("1541_input.img")],
        },
        module.AnalysisConditions(400.0, 490.0),
    )

    assert len(actual) == 8
    assert actual["sample_id"].unique().tolist() == ["1537", "1541"]
    assert actual["temperature_K"].unique().tolist() == [10.0, 50.0]
    assert actual["peak_emission_intensity"].tolist() == [
        2.0,
        4.0,
        2.0,
        4.0,
        2.0,
        4.0,
        2.0,
        4.0,
    ]
    assert actual["normalized_peak_emission_intensity"].tolist() == [
        0.5,
        1.0,
        0.5,
        1.0,
        0.5,
        1.0,
        0.5,
        1.0,
    ]


def test_build_sample_wavelength_comparison_requires_common_temperatures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = load_script_module()

    def fake_build(
        input_files: list[Path],
        *_: object,
        **__: object,
    ) -> pd.DataFrame:
        sample_id = input_files[0].stem.split("_", maxsplit=1)[0]
        temperatures = [10.0] if sample_id == "1537" else [50.0]
        return spectrum_table(sample_id, temperatures)

    monkeypatch.setattr(module, "build_wavelength_spectra_table", fake_build)
    with pytest.raises(ValueError, match="identical temperature"):
        module.build_sample_wavelength_comparison_table(
            {
                "1537": [Path("1537_input.img")],
                "1541": [Path("1541_input.img")],
            },
            module.AnalysisConditions(400.0, 490.0),
        )


def test_write_sample_wavelength_comparison_outputs_creates_csv_and_png(
    tmp_path: Path,
) -> None:
    module = load_script_module()
    tables = []
    for sample_id in ("1537", "1541"):
        table = spectrum_table(sample_id, [10.0, 50.0]).rename(
            columns={"emission_amount": "peak_emission_intensity"}
        )
        table["normalized_peak_emission_intensity"] = (
            table["peak_emission_intensity"] / 4.0
        )
        tables.append(table)
    plot_table = pd.concat(tables, ignore_index=True)
    output_csv = tmp_path / "nested" / "comparison.csv"
    output_png = tmp_path / "nested" / "comparison.png"

    module.write_sample_wavelength_comparison_outputs(
        plot_table,
        output_csv,
        output_png,
    )

    pd.testing.assert_frame_equal(
        pd.read_csv(output_csv, dtype={"sample_id": str}),
        plot_table,
        check_dtype=False,
    )
    assert output_png.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert output_png.stat().st_size > 10_000
