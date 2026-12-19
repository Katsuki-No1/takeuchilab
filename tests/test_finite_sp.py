from pathlib import Path
import json
import runpy

import pytest

HERE = Path(__file__).resolve().parents[1] / "nextnano/input/2026-12-19_1541_finite_SP"
builder = runpy.run_path(str(HERE / "build.py"))


def fixture(mode):
    # Artificial parser fixture only. No 1541 measurements.
    c = json.loads((HERE / "conditions.template.json").read_text())
    c.update(condition_source="synthetic syntax check ONLY", mode=mode, temperature_K=123,
             n_GaN_nm=12, buffer_nm=4, cap_nm=0 if mode == "dark" else 3,
             donors_cm3=1e16, donor_energy_eV=0.02, donor_degeneracy=2)
    for i, values in enumerate(c["cw"].values()):
        values.update(generation_cm3_s=1e18*i, mu_n_cm2_Vs=51, mu_p_cm2_Vs=12,
                      tau_n_s=2e-9, tau_p_s=3e-9, nref_n_cm3=1e17, nref_p_cm3=2e17,
                      B_cm3_s=7e-11)
    return c


@pytest.mark.parametrize("mode", ["dark", "cw"])
def test_inputs_only(tmp_path, mode):
    target = tmp_path / mode
    c = fixture(mode)
    builder["build"](c, target)
    meta = json.loads((target / "variants.json").read_text())
    assert len(meta["record_ids"]) == 110 and meta["conditions"] == c
    assert meta["bulk"]["order"] == list(builder["KEYS"])
    for case, settings in meta["cases"].items():
        text = (target / (case + ".nnp")).read_text()
        assert text.count("semiellipsoid") == 3
        assert "x = yes y = yes z = no" in text
        assert "z = [0.5, 35.8]" in text and "no_density = no" in text
        assert "name = fermi" not in text and "ohmic {" in text
        assert "name = ND conc = 1e+16" in text
        assert "temperature = 123" in text
        assert "p1 = -0.034 " in text and "e31 = -0.3336 " in text
        assert settings["source_fraction"] == 1
        assert settings["geometry"]["QD_x"] == .4
        assert ("Barrier_" in text) == (case != "Al00")
        if mode == "cw":
            assert "current_poisson {} quantum_current_poisson" in text
            assert "enable_generation = yes" in text and "mumax = 100" not in text
            assert "mumax = 51" in text and "mumax = 12" in text
            assert text.count("add = no") == 11
            assert "tau_n = 2e-09" in text and "radiative { c = 7e-11 }" in text
        else:
            assert "poisson {} quantum_poisson" in text
            assert "generation {" not in text and "currents {" not in text
    with pytest.raises(FileExistsError):
        builder["build"](c, target)


def test_no_sample_defaults(tmp_path):
    cfg = json.loads((HERE / "conditions.template.json").read_text())
    for key in ("donors_cm3", "temperature_K", "condition_source"):
        c = fixture("dark")
        c[key] = cfg[key]
        with pytest.raises(ValueError):
            builder["build"](c, tmp_path / "incomplete")
    c = fixture("cw")
    c["cw"]["WL_In10"]["tau_n_s"] = None
    with pytest.raises(ValueError, match="tau_n_s"):
        builder["build"](c, tmp_path / "incomplete")
    assert not (tmp_path / "incomplete").exists()
