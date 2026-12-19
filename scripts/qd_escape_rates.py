"""Validate, predict or compare QD thermal escape models using a JSON manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy
from scipy.linalg import cholesky, solve_triangular
from scipy.optimize import least_squares

from tlab_analysis import escape_rates as rates
from tlab_analysis import trpl

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    result = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


@dataclass
class Measurement:
    spec: dict
    wavelength: np.ndarray
    time: np.ndarray | None
    edges: np.ndarray | None
    all_wavelengths: np.ndarray
    all_times: np.ndarray | None
    raw: np.ndarray | None
    measured: np.ndarray | None
    time_mask: np.ndarray | None
    wavelength_mask: np.ndarray
    fit_mask: np.ndarray
    reference_mask: np.ndarray | None
    reference_level: float
    uncertainty: np.ndarray | None
    covariance_factor: np.ndarray | None
    provenance: dict

    def whiten(self, difference):
        values = difference[self.fit_mask]
        if self.covariance_factor is not None:
            return solve_triangular(self.covariance_factor, values, lower=True)
        return values / self.uncertainty[self.fit_mask]


def source_data(spec, directory):
    source = spec["source"]
    kind = source["format"]
    if kind == "inline":
        return source, {"format": kind}
    path = (directory / source["path"]).resolve(strict=True)
    provenance = {"path": str(path), "sha256": sha256(path), "format": kind}
    if kind == "npz":
        with np.load(path, allow_pickle=False) as archive:
            return dict(archive), provenance
    if kind == "img" and spec["kind"] == "trpl":
        image = trpl.read_file(path)
        provenance["img_header_metadata"] = image.metadata
        return {
            "time_ns": np.sort(image.time.unique()) * source["time_scale_to_ns"],
            "wavelength_nm": np.sort(image.wavelength.unique()) * source["wavelength_scale_to_nm"],
            "values": image.to_streak_image(),
        }, provenance
    if kind == "xlsx_cell" and spec["kind"] == "cwpl":
        from openpyxl import load_workbook

        workbook = load_workbook(path, read_only=True, data_only=True)
        try:
            sheet = workbook[source["sheet"]]
            if float(sheet[source["temperature_cell"]].value) != spec["temperature_K"]:
                raise ValueError("CWPL workbook temperature differs from manifest")
            value = float(sheet[source["intensity_cell"]].value)
        finally:
            workbook.close()
        provenance.update(sheet=source["sheet"], cell=source["intensity_cell"],
                          temperature_cell=source["temperature_cell"])
        return {"wavelength_nm": [source["representative_wavelength_nm"]],
                "values": [value]}, provenance
    raise ValueError(f"unsupported source format for {spec['kind']}: {kind}")


def window(axis, interval, name):
    lo, hi = interval
    if not np.isfinite([lo, hi]).all() or lo > hi:
        raise ValueError(f"invalid {name} bounds")
    use = (axis >= lo) & (axis <= hi)
    if not use.any():
        raise ValueError(f"no points in {name}")
    return use


def load_measurement(spec, directory):
    data, provenance = source_data(spec, directory)
    wave = np.asarray(data["wavelength_nm"], dtype=float)
    if (wave.ndim != 1 or not len(wave) or np.any(np.diff(wave) <= 0)
            or np.any(wave <= 0) or not np.isfinite(wave).all()):
        raise ValueError("wavelengths must be positive and increasing")
    wave_mask = window(wave, spec.get("wavelength_window_nm", [wave[0], wave[-1]]),
                       "wavelength window")
    raw = np.asarray(data["values"], dtype=float) if "values" in data else None
    source_time = None
    time_mask = None
    reference_mask = None
    baseline = 0.
    edges = None
    time = None
    selection = wave_mask
    shape = wave.shape
    if spec["kind"] == "trpl":
        source_time = np.asarray(data["time_ns"], dtype=float)
        source_edges = rates.bin_edges(source_time)
        analysis = spec["analysis_time_ns"]
        time_mask = window(source_time, analysis, "analysis time")
        edge_indices = np.flatnonzero(time_mask)
        edges = source_edges[edge_indices[0]:edge_indices[-1]+2]
        time = source_time[time_mask]
        shape = (len(source_time), len(wave))
        selection = np.ix_(time_mask, wave_mask)
    if raw is not None and raw.shape != shape:
        raise ValueError(f"input values shape must be {shape}")

    excluded_rows = np.asarray(spec.get("exclude_time_rows", []), dtype=int)
    if len(excluded_rows) and (source_time is None or
            np.any((excluded_rows < 0) | (excluded_rows >= len(source_time)))):
        raise ValueError("excluded rows must index the original TRPL time axis")
    background = spec["background"]
    if background["mode"] == "scalar_reference":
        if source_time is None or raw is None:
            raise ValueError("scalar_reference requires a TRPL image")
        reference_mask = window(source_time, background.get("time_ns", [950., 990.]),
                                "background reference")
        reference_mask[excluded_rows] = False
        if ("exclude_at_or_above" in spec
                and np.any(raw[reference_mask] >= spec["exclude_at_or_above"])):
            raise ValueError("baseline includes a saturated row; exclude that row explicitly")
        reference = raw.sum(axis=1)[reference_mask]
        if len(reference) < 2 or not np.isfinite(reference).all():
            raise ValueError("scalar reference needs at least two complete rows")
        baseline = float(reference.mean() / len(wave))
    elif background["mode"] != "fixed":
        raise ValueError("background mode must be fixed or scalar_reference")

    measured = None if raw is None else raw[selection] - baseline
    full_mask = np.broadcast_to(np.asarray(data.get("mask", True), dtype=bool), shape).copy()
    if raw is not None:
        full_mask &= np.isfinite(raw)
        if "exclude_at_or_above" in spec:
            full_mask &= raw < spec["exclude_at_or_above"]
    if time_mask is not None:
        full_mask[excluded_rows, :] = False
    mask = full_mask[selection]
    if not mask.any():
        raise ValueError("all points in observation window are excluded")
    sigma = spec.get("sigma", data.get("sigma"))
    factor = None
    if "covariance" in data:
        if sigma is not None:
            raise ValueError("supply either sigma or covariance")
        covariance = np.asarray(data["covariance"], dtype=float)
        if covariance.shape != (int(mask.sum()),) * 2:
            raise ValueError("covariance must match included points in row-major order")
        if not np.isfinite(covariance).all() or not np.allclose(covariance, covariance.T):
            raise ValueError("covariance must be finite and symmetric")
        factor = cholesky(covariance, lower=True)
    if sigma is not None:
        sigma = np.broadcast_to(np.asarray(sigma, dtype=float), shape)[selection]
        if not np.isfinite(sigma[mask]).all() or np.any(sigma[mask] <= 0):
            raise ValueError("included points require finite, positive sigma")
    provenance["corrections"] = {
        "scalar_subtracted": baseline,
        "reference_v_mean": baseline * len(wave) if reference_mask is not None else None,
        "reference_rows": int(reference_mask.sum()) if reference_mask is not None else 0,
        "total_wavelength_pixels": len(wave),
        "intensity_smoothing": False,
        "negative_clipping": False,
        "intensity_normalization": False,
        "energy_density_conversion": False,
        "analysis_end_ns": float(time[-1]) if time is not None else None,
        "explicitly_excluded_time_rows": excluded_rows.tolist(),
    }
    return Measurement(spec, wave[wave_mask], time, edges, wave, source_time, raw,
                       measured, time_mask, wave_mask, mask, reference_mask,
                       baseline, sigma, factor, provenance)


def resolve(value, parameters):
    if isinstance(value, dict):
        if set(value) == {"parameter"}:
            return parameters[value["parameter"]]
        return {key: resolve(item, parameters) for key, item in value.items()}
    if isinstance(value, list):
        return [resolve(item, parameters) for item in value]
    return value


def rate_value(value, spec):
    if not isinstance(value, dict):
        return float(rates.nonnegative(value, "rate"))
    temperature = spec["temperature_K"]
    pre = value["prefactor_ns_inv"]
    if "barrier_records" in value:
        matching = [row for row in value["barrier_records"]
                    if np.isclose(row["al_fraction"], spec["al_fraction"], atol=1e-10, rtol=0)
                    and np.isclose(row["temperature_K"], temperature, atol=1e-7, rtol=0)]
        if len(matching) != 1:
            raise ValueError("one nextnano barrier required at the specified Al fraction and temperature")
        return rates.thermal_rate(pre, matching[0]["activation_proxy_eV"], temperature)
    if "barrier_by_al_eV" in value:
        table = {float(key): val for key, val in value["barrier_by_al_eV"].items()}
        return rates.thermal_rate(pre, table[spec["al_fraction"]], temperature)
    barrier = value.get("activation_eV", 0)
    if "target_minus_origin_eV" in value:
        barrier += max(value["target_minus_origin_eV"], 0)
        if "distance_nm" in value:
            distance = float(rates.nonnegative(value["distance_nm"], "hop distance"))
            length = value["localization_nm"]
            if not np.isfinite(length) or length <= 0:
                raise ValueError("positive localization length required")
            pre *= np.exp(-2 * distance / length)
    return rates.thermal_rate(pre, barrier, temperature)


def partition_logs(model, temperature):
    groups = model["partitions"]
    if any("dimension" in g for g in groups.values()):
        if not all("dimension" in g for g in groups.values()):
            raise ValueError("do not mix sheet densities with unspecified state counts")
        return {s: rates.log_sheet_partition(g, temperature) for s, g in groups.items()}
    return {s: rates.log_partition(g["energy_eV"], g["state_count"], temperature)
            for s, g in groups.items()}


def channel(model, spec, states, name):
    return state_vector({s: rate_value(v, spec) for s, v in model.get(name, {}).items()},
                        states, name)


def kinetic_model(model, spec):
    states, allowed = rates.MODELS[model["topology"]]
    definition = model.get("rates_ns_inv", {})
    if set(definition) - set(allowed):
        raise ValueError(f"unsupported transition in {model['topology']}")
    routes = {key: rate_value(value, spec) for key, value in definition.items()
              if not (isinstance(value, dict) and "balance_from" in value)}
    partitions = None
    for edge, value in definition.items():
        if not isinstance(value, dict) or "balance_from" not in value:
            continue
        origin, target = edge.split(":")
        reverse = value["balance_from"]
        if reverse != f"{target}:{origin}" or reverse not in routes:
            raise ValueError(f"{edge}: balance_from must be an explicit reverse edge")
        if partitions is None:
            partitions = partition_logs(model, spec["temperature_K"])
        routes[edge] = (float(np.exp(np.log(routes[reverse]) + partitions[target]
                                     - partitions[origin])) if routes[reverse] else 0.)
    radiative = channel(model, spec, states, "radiative_ns_inv")
    if "nonradiative_ns_inv" in model or "outflow_ns_inv" in model:
        if "removal_ns_inv" in model:
            raise ValueError("choose total removal or explicit channels, not both")
        nonrad = channel(model, spec, states, "nonradiative_ns_inv")
        outflow = channel(model, spec, states, "outflow_ns_inv")
        removal = dict(zip(states, radiative + nonrad + outflow))
    else:
        removal = {key: rate_value(value, spec) for key, value in model["removal_ns_inv"].items()}
    generator, transfer, loss = rates.population_matrix(states, removal, routes)
    if np.any(radiative > loss):
        raise ValueError("radiative rate must be included in total removal")
    return states, generator, transfer, loss, radiative


def state_vector(mapping, states, label):
    if set(mapping) - set(states):
        raise ValueError(f"{label} refers to a state outside {states}")
    return rates.nonnegative([mapping.get(state, 0) for state in states], label)


def predict(model, measurement, parameters, *, details=False):
    spec = resolve(measurement.spec, parameters)
    model = resolve(model, parameters)
    override = model.get("conditions", {}).get(spec["id"], {})
    if override:
        if set(override) - {"excitation", "generation", "optics"}:
            raise ValueError("model overrides may only change excitation, generation or optics")
        spec = {**spec, **override}
    states, generator, transfer, loss, radiative = kinetic_model(model, spec)
    response = rates.LinearResponse(generator)
    optics = {**spec["optics"], "temperature_K": spec["temperature_K"]}
    if ("weights" not in optics and "energy_bounds_eV" not in optics
            and len(measurement.all_wavelengths) >= 2):
        edges_nm = rates.bin_edges(measurement.all_wavelengths)
        bounds = np.column_stack((rates.HC_EV_NM / edges_nm[1:],
                                  rates.HC_EV_NM / edges_nm[:-1]))
        optics["energy_bounds_eV"] = bounds[measurement.wavelength_mask]
    weights, fp = rates.spectral_weights(optics, measurement.wavelength, states, radiative)
    qd_mask = np.array([s in ("H", "L", "B") for s in states])
    if model.get("qd_only", False):
        weights[:, ~qd_mask] = 0.
    gain = float(rates.nonnegative(spec["gain"], "detection gain"))
    background = spec["background"].get("value", 0.)
    if spec["kind"] == "cwpl":
        generation = state_vector(spec["generation"], states, "CW generation")
        population = response.steady(generation)
        observed = gain * (weights @ population)
        internal = weights @ population
        cumulative = None
    else:
        excitation = spec["excitation"]
        injection = state_vector(excitation["injection"], states, "pulse injection")
        width = excitation["pulse_width_ns"]
        pulse = response.pulse(injection, width, excitation.get("period_ns"))
        zero = np.asarray(excitation["time_zero_ns"], dtype=float)
        if not np.isfinite(zero).all():
            raise ValueError("time_zero_ns must be finite")
        observed = rates.observe_pulse(pulse, measurement.edges, weights, zero, spec["irf"])
        if spec["time_bin_signal"] == "mean":
            observed /= np.diff(measurement.edges)[:, None]
        observed *= gain
        if details:
            laser_t0 = float(excitation.get("population_time_zero_ns", zero.ravel()[0]))
            population = pulse(measurement.time - laser_t0)
            cumulative = np.diff(pulse(measurement.edges[[0, -1]] - laser_t0,
                                       integrated=True), axis=0)[0]
            internal = population @ weights.T
    result = observed + np.asarray(background)
    if not np.isfinite(result).all():
        raise ValueError("nonfinite model prediction")
    if not details:
        return result
    flux = population[..., None, :] * transfer
    detail = {
        "states": np.asarray(states), "generator_ns_inv": generator, "population": population,
        "forward_flux": flux, "net_flux": flux - flux.swapaxes(-1, -2),
        "removed_rate": population * loss, "radiative_rate": population * radiative,
        "optical_weights": weights, "fabry_perot_at_centers": fp,
        "before_irf": internal, "mode_decay_ns_inv": -response.eigenvalues,
        "background": np.broadcast_to(background, result.shape),
    }
    if model.get("arrival_budget", False):
        source = generation if spec["kind"] == "cwpl" else injection
        outflow = channel(model, spec, states, "outflow_ns_inv")
        detail.update(rates.arrival_budget(generator, source, qd_mask, radiative, outflow))
        if "partitions" in model:
            logs = partition_logs(model, spec["temperature_K"])
            detail["log_partitions"] = np.array([logs[s] for s in states])
    if cumulative is not None:
        detail["passages_in_window"] = cumulative[None, :] * transfer
        detail["removal_in_window"] = cumulative * loss
        detail["radiative_in_window"] = cumulative * radiative
        # Use the IRF-broadened time trace, in bin-integrated units for moments.
        widths = np.diff(measurement.edges)[:, None]
        signal = observed if spec["time_bin_signal"] == "mean" else observed / widths
        tau = np.full(signal.shape, np.nan)
        if len(signal) >= 2:
            derivative = np.gradient(signal, measurement.time, axis=0)
            np.divide(-signal, derivative, out=tau, where=(signal > 0) & (derivative < 0))
        total = np.sum(signal * widths, axis=0)
        mean_time = np.full(total.shape, np.nan)
        moment = ((measurement.time[:, None]-zero) * signal * widths).sum(axis=0)
        np.divide(moment, total, out=mean_time, where=total > 0)
        detail["apparent_tau_ns"] = tau
        detail["mean_emission_time_ns"] = mean_time
        band_names, band_masks, band_predictions, band_data = [], [], [], []
        for name, bounds in spec.get("wavelength_bands_nm", {}).items():
            band = window(measurement.wavelength, bounds, f"wavelength band {name}")
            include = measurement.fit_mask[:, band]
            band_names.append(name)
            band_masks.append(band)
            predicted = np.where(include, result[:, band], 0).sum(axis=1)
            band_predictions.append(np.where(include.any(axis=1), predicted, np.nan))
            if measurement.measured is not None:
                observed_band = np.where(include, measurement.measured[:, band], 0).sum(axis=1)
                band_data.append(np.where(include.any(axis=1), observed_band, np.nan))
        if band_names:
            detail["band_names"] = np.array(band_names)
            detail["band_wavelength_masks"] = np.stack(band_masks)
            detail["band_prediction"] = np.stack(band_predictions)
        if band_data:
            detail["band_observed"] = np.stack(band_data)
    return result, detail


def fit(model, data, *, fixed=None, targets=None):
    parameters = model.get("parameters", {})
    values = {name: float(p["value"]) for name, p in parameters.items()}
    values.update(fixed or {})
    free = [name for name, p in parameters.items() if "bounds" in p and name not in (fixed or {})]
    limits = np.asarray([parameters[name]["bounds"] for name in free]).reshape(-1, 2)
    train = [item for item in data if not item.spec.get("holdout", False)]

    def residual(vector):
        current = {**values, **dict(zip(free, vector))}
        blocks = []
        for item in train:
            expected = predict(model, item, current)
            observed = item.measured if targets is None else targets[item.spec["id"]]
            blocks.append(item.whiten(expected - observed))
        return np.concatenate(blocks)

    if not free:
        r = residual([])
        return values, {"chi2": float(r @ r), "free": [], "success": True}
    start = [values[name] for name in free]
    result = least_squares(residual, start, bounds=(limits[:, 0], limits[:, 1]),
                           x_scale="jac", max_nfev=model.get("max_nfev", 400))
    values.update(zip(free, result.x.tolist()))
    return values, {"chi2": float(result.fun @ result.fun), "free": free,
                    "success": bool(result.success), "message": result.message,
                    "jacobian_singular_values": np.linalg.svd(result.jac, compute_uv=False).tolist(),
                    "active_bounds": dict(zip(free, result.active_mask.tolist()))}


def fit_checks(measurements):
    if all(item.spec.get("holdout", False) for item in measurements):
        raise ValueError("at least one training observation required")
    for item in measurements:
        if item.measured is None or (item.uncertainty is None and item.covariance_factor is None):
            raise ValueError(f"{item.spec['id']}: fit requires values and supplied uncertainties")


def read_manifest(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def unset_fields(value, prefix=""):
    """Locate editable placeholders without opening any measurement file."""
    if value is None:
        yield prefix
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from unset_fields(item, f"{prefix}.{key}" if prefix else key)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from unset_fields(item, f"{prefix}[{index}]")


def preflight(config, directory):
    issues = [f"Unset: {field}" for field in unset_fields(config)]
    for spec in config["measurements"]:
        source = spec["source"]
        if source["format"] == "inline" or not source.get("path"):
            continue
        candidate = directory / source["path"]
        if not candidate.is_file():
            issues.append(f"Missing file ({spec['id']}): {candidate}")
    return issues


def load_manifest(path):
    config = read_manifest(path)
    models = config["models"]
    data = config["measurements"]
    if not models or not data or len({item["id"] for item in data}) != len(data):
        raise ValueError("provide models and uniquely named measurements")
    samples = {str(item["sample_id"]) for item in data}
    if len(samples) != 1 or samples != {str(config["sample_id"])}:
        raise ValueError("one manifest analyzes one sample")
    cohorts = set()
    for item in data:
        cohorts.add(item["cohort"])
        if (item["kind"] not in {"trpl", "cwpl"} or not np.isfinite(item["temperature_K"])
                or item["temperature_K"] <= 0 or not 0 <= item["al_fraction"] <= 1):
            raise ValueError(f"invalid conditions for {item['id']}")
        if item["kind"] == "trpl" and item["time_bin_signal"] not in {"integral", "mean"}:
            raise ValueError("time_bin_signal must be integral or mean")
    if len(cohorts) > 1 and not config.get("shared_rates_reason"):
        raise ValueError("justify shared rate parameters across measurement cohorts")
    loaded = [load_measurement(item, path.parent) for item in data]
    seen = set()
    for item in loaded:
        source = item.provenance
        if "sha256" in source:
            key = (source["sha256"], source.get("sheet"), source.get("cell"))
            if key in seen:
                raise ValueError(f"{item.spec['id']}: duplicate input data")
            seen.add(key)
    for model in models.values():
        rates.MODELS[model["topology"]]
        for edge, value in model.get("rates_ns_inv", {}).items():
            if not isinstance(value, dict) or "nextnano_proxy" not in value:
                continue
            proxy = value["nextnano_proxy"]
            table_path = (path.parent / proxy["path"]).resolve(strict=True)
            table = json.loads(table_path.read_text(encoding="utf-8"))
            if table["sample_id"] != str(config["sample_id"]):
                raise ValueError(f"{edge}: different nextnano sample")
            quantity = proxy["quantity"]
            if quantity not in {"geometric_barrier_eV", "receiving_gap_eV"}:
                raise ValueError("select a geometric barrier or receiving-state gap")
            selected = [row for row in table["paths"] if row["carrier"] == proxy["carrier"]
                        and row["route"] == proxy["route"]]
            if not selected or any(row[quantity] is None for row in selected):
                raise ValueError(f"{edge}: requested nextnano quantity is unavailable")
            value["barrier_records"] = [
                {"temperature_K": row["temperature_K"], "al_fraction": row["al_fraction"],
                 "case": row["case"], "activation_proxy_eV": max(row[quantity], 0.)}
                for row in selected
            ]
            proxy["sha256"] = sha256(table_path)
            proxy["resolved_path"] = str(table_path)
        for name, parameter in model.get("parameters", {}).items():
            value = parameter["value"]
            if not np.isfinite(value):
                raise ValueError(f"{name}: provide a finite parameter value")
            if "bounds" in parameter:
                lo, hi = parameter["bounds"]
                if not np.isfinite([lo, hi]).all() or lo >= hi or not lo <= value <= hi:
                    raise ValueError(f"{name}: initial value must be within finite bounds")
    return config, loaded


def profile(model, measurements, best):
    result = {}
    for name, grid in model.get("profile", {}).items():
        lo, hi = model["parameters"][name]["bounds"]
        if not grid or any(not lo <= point <= hi for point in grid):
            raise ValueError(f"profile grid for {name} must be inside its fit bounds")
        start_model = {**model, "parameters": {
            key: {**definition, "value": best[key]}
            for key, definition in model["parameters"].items()
        }}
        result[name] = []
        for point in grid:
            _, stats = fit(start_model, measurements, fixed={name: point})
            result[name].append({"value": point, "chi2": stats["chi2"],
                                 "success": stats["success"]})
    return result


def bootstrap_comparison(comparison, models, data, fitted):
    null_name, alternative_name = comparison["null"], comparison["alternative"]
    repetitions, seed = comparison["replicates"], comparison["seed"]
    if not isinstance(repetitions, int) or repetitions <= 0:
        raise ValueError("bootstrap replicates must be a positive integer")
    null, alt = models[null_name], models[alternative_name]
    values, null_fit = fitted[null_name]
    alt_fit = fitted[alternative_name][1]
    if not null_fit["success"] or not alt_fit["success"]:
        raise ValueError("bootstrap needs converged null and alternative fits")
    observed_delta = null_fit["chi2"] - alt_fit["chi2"]
    training = [item for item in data if not item.spec.get("holdout", False)]
    expectations = {item.spec["id"]: predict(null, item, values) for item in training}
    rng = np.random.default_rng(seed)
    simulated = []
    for _ in range(repetitions):
        target = {}
        for item in training:
            expected = expectations[item.spec["id"]]
            noisy = expected.copy()
            noise = rng.normal(size=int(item.fit_mask.sum()))
            if item.covariance_factor is not None:
                noise = item.covariance_factor @ noise
            else:
                noise *= item.uncertainty[item.fit_mask]
            noisy[item.fit_mask] += noise
            target[item.spec["id"]] = noisy
        _, null_stat = fit(null, data, targets=target)
        _, alt_stat = fit(alt, data, targets=target)
        simulated.append(null_stat["chi2"] - alt_stat["chi2"]
                         if null_stat["success"] and alt_stat["success"] else None)
    accepted = [value for value in simulated if value is not None]
    return {**comparison, "observed_delta_chi2": observed_delta,
            "simulated_delta_chi2": simulated,
            "tail_fraction": (1 + sum(value >= observed_delta for value in accepted))
            / (1 + len(accepted)) if accepted else None}


def diagnostics(directory, observations, predictions):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for index, item in enumerate(observations):
        label = item.spec["id"]
        if item.time is not None and item.raw is not None:
            fig, (image_ax, v_ax) = plt.subplots(2, 1, figsize=(8, 7), layout="constrained")
            mesh = image_ax.pcolormesh(item.all_wavelengths, item.all_times, item.raw,
                                       shading="auto")
            fig.colorbar(mesh, ax=image_ax, label="Raw signal")
            image_ax.set(xlabel="Wavelength (nm)", ylabel="Time (ns)", title=label)
            for x in (item.wavelength[0], item.wavelength[-1]):
                image_ax.axvline(x, color="white", ls="--")
            for y in (item.time[0], item.time[-1]):
                image_ax.axhline(y, color="white", ls="--")
            v_trace = item.raw.sum(axis=1)
            v_ax.plot(item.all_times, v_trace, label="Sum over all wavelengths")
            if item.reference_mask is not None:
                use = item.reference_mask
                v_ax.scatter(item.all_times[use], v_trace[use], s=9, label="Baseline rows")
                v_ax.axhline(item.reference_level * len(item.all_wavelengths),
                             color="black", ls=":", label="Reference mean")
            v_ax.axvspan(item.time[0], item.time[-1], alpha=.15, label="Analysis window")
            v_ax.set(xlabel="Time (ns)", ylabel="Raw wavelength sum")
            v_ax.legend()
            fig.savefig(directory / f"input_{index:02d}.png", dpi=150)
            plt.close(fig)
        if item.time is None:
            fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
            if item.measured is not None:
                ax.plot(item.wavelength[item.fit_mask], item.measured[item.fit_mask],
                        "o", label="Measured")
            for name, grouped in predictions.items():
                expected, _ = grouped[index]
                ax.plot(item.wavelength, expected, ".-", label=name)
            ax.set(xlabel="Wavelength (nm) or band label", ylabel="CWPL signal", title=label)
            ax.legend()
            fig.savefig(directory / f"cwpl_{index:02d}.png", dpi=150)
            plt.close(fig)
            continue
        for number, (name, grouped) in enumerate(predictions.items()):
            expected, detail = grouped[index]
            fig, axes = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
            measured = None if item.measured is None else np.where(
                item.fit_mask, item.measured, np.nan)
            residual = None if measured is None else measured - expected
            limit_data = expected if measured is None else np.r_[expected.ravel(), measured.ravel()]
            limits = (float(np.nanmin(limit_data)), float(np.nanmax(limit_data)))
            for ax, values, title in zip(axes[0], (measured, expected, residual),
                                         ("Measured", "Predicted", "Measured − predicted")):
                if values is not None:
                    scale = {"vmin": limits[0], "vmax": limits[1]} if values is not residual else {
                        "cmap": "coolwarm", "vmin": -np.nanmax(abs(values)),
                        "vmax": np.nanmax(abs(values))}
                    mesh = ax.pcolormesh(item.wavelength, item.time, values, shading="auto",
                                         **scale)
                    fig.colorbar(mesh, ax=ax)
                ax.set(title=title, xlabel="Wavelength (nm)", ylabel="Time (ns)")
            trace_ax, population_ax, flux_ax = axes[1]
            for channel in np.unique(np.linspace(0, len(item.wavelength)-1, 3, dtype=int)):
                line, = trace_ax.plot(item.time, expected[:, channel],
                                      label=f"{item.wavelength[channel]:.1f} nm")
                if measured is not None:
                    trace_ax.plot(item.time, measured[:, channel], ".", ms=2, color=line.get_color())
            for column, state in enumerate(detail["states"]):
                population_ax.plot(item.time, detail["population"][:, column], label=str(state))
            for receiver, origin in zip(*np.nonzero(np.tril(np.abs(detail["generator_ns_inv"])
                                                 + np.abs(detail["generator_ns_inv"].T), -1))):
                states = detail["states"]
                flux_ax.plot(item.time, detail["net_flux"][:, receiver, origin],
                             label=f"{states[origin]} → {states[receiver]}")
            for ax, ylabel in zip(axes[1], ("Observed signal", "Population", "Net rate (1/ns)")):
                ax.set(xlabel="Time (ns)", ylabel=ylabel)
                if ax.lines:
                    ax.legend(fontsize=8)
            fig.suptitle(f"{label} · {name}")
            fig.savefig(directory / f"trpl_{index:02d}_model_{number:02d}.png", dpi=150)
            plt.close(fig)
            fig, (tau_ax, moment_ax, band_ax) = plt.subplots(
                1, 3, figsize=(12, 3.8), layout="constrained")
            tau = np.ma.masked_invalid(detail["apparent_tau_ns"])
            mesh = tau_ax.pcolormesh(item.wavelength, item.time, tau, shading="auto")
            fig.colorbar(mesh, ax=tau_ax, label="Apparent decay time (ns)")
            tau_ax.set(xlabel="Wavelength (nm)", ylabel="Time (ns)")
            moment_ax.plot(item.wavelength, detail["mean_emission_time_ns"], ".-")
            moment_ax.set(xlabel="Wavelength (nm)", ylabel="Mean emission time (ns)")
            if "band_names" in detail:
                for k, band in enumerate(detail["band_names"]):
                    line, = band_ax.plot(item.time, detail["band_prediction"][k], label=band)
                    if "band_observed" in detail:
                        band_ax.plot(item.time, detail["band_observed"][k], ".", ms=2,
                                     color=line.get_color())
                band_ax.legend()
            band_ax.set(xlabel="Time (ns)", ylabel="Band signal")
            fig.suptitle(f"{label} · {name}")
            fig.savefig(directory / f"trpl_timing_{index:02d}_model_{number:02d}.png", dpi=150)
            plt.close(fig)


def plot_profiles(directory, summaries):
    import matplotlib.pyplot as plt

    for index, (name, stats) in enumerate(summaries.items()):
        profiles = stats.get("profiles", {})
        if not profiles:
            continue
        fig, axes = plt.subplots(1, len(profiles), figsize=(4*len(profiles), 3.8),
                                 squeeze=False, layout="constrained")
        for ax, (parameter, rows) in zip(axes.ravel(), profiles.items()):
            ok = [row for row in rows if row["success"]]
            ax.plot([row["value"] for row in ok],
                    [row["chi2"] - stats["chi2"] for row in ok], ".-")
            ax.set(xlabel=parameter, ylabel="Profile Δχ²")
        fig.suptitle(name)
        fig.savefig(directory / f"profile_{index:02d}.png", dpi=150)
        plt.close(fig)


def write_results(mode, manifest, config, data, destination):
    fitted = {
        name: fit(model, data) if mode == "fit" else
        ({key: item["value"] for key, item in model.get("parameters", {}).items()}, {})
        for name, model in config["models"].items()
    }
    arrays = {}
    summaries = {}
    predictions = {}
    for index, item in enumerate(data):
        for key in ("wavelength", "time", "edges", "all_wavelengths", "all_times", "raw",
                    "measured", "time_mask", "wavelength_mask", "fit_mask", "reference_mask",
                    "uncertainty", "covariance_factor"):
            value = getattr(item, key)
            if value is not None:
                arrays[f"d{index}/{key}"] = value
    for number, (name, model) in enumerate(config["models"].items()):
        values, stats = fitted[name]
        summaries[name] = {"parameters": values, **stats}
        if mode == "fit":
            summaries[name]["profiles"] = profile(model, data, values)
        predictions[name] = []
        for index, item in enumerate(data):
            expected, detail = predict(model, item, values, details=True)
            predictions[name].append((expected, detail))
            prefix = f"m{number}/d{index}"
            arrays[f"{prefix}/predicted"] = expected
            arrays.update({f"{prefix}/{key}": value for key, value in detail.items()})
            if item.measured is not None:
                residual = item.measured - expected
                arrays[f"{prefix}/residual"] = residual
                if mode == "fit":
                    normalized = item.whiten(residual)
                    summaries[name].setdefault("chi2_by_observation", {})[item.spec["id"]] = {
                        "chi2": float(normalized @ normalized), "points": len(normalized),
                        "holdout": item.spec.get("holdout", False),
                    }
    bootstrap = []
    if mode == "fit":
        bootstrap = [bootstrap_comparison(item, config["models"], data, fitted)
                     for item in config.get("bootstrap_comparisons", [])]
    record = {
        "mode": mode, "manifest_sha256": sha256(manifest), "sample_id": config["sample_id"],
        "model_order": list(config["models"]), "results": summaries,
        "resolved_model_specs": config["models"],
        "bootstrap_comparisons": bootstrap,
        "observations": [{"condition": item.spec, **item.provenance} for item in data],
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "scipy": scipy.__version__},
        "units": {"time": "ns", "energy": "eV", "wavelength": "nm", "rate": "1/ns",
                  "population": "effective population", "flux_axis": "target, origin"},
    }
    with tempfile.TemporaryDirectory(prefix=".escape_rates_", dir=destination.parent) as temp:
        staged = Path(temp) / "complete"
        figures = staged / "visualize"
        figures.mkdir(parents=True)
        diagnostics(figures, data, predictions)
        if mode == "fit":
            plot_profiles(figures, summaries)
        np.savez_compressed(staged / "arrays.npz", **arrays)
        shutil.copyfile(manifest, staged / "manifest.json")
        (staged / "summary.json").write_text(
            json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
        (staged / "README.md").write_text(
            f"# QD thermal escape model · {config['sample_id']}\n\n"
            f"Mode: {mode}. The manifest declares observations and model assumptions.\n\n"
            "- [Run settings](manifest.json)\n- [Results and provenance](summary.json)\n"
            "- [Numerical arrays](arrays.npz)\n- [Diagnostic figures](visualize/)\n",
            encoding="utf-8",
        )
        if destination.exists():
            raise FileExistsError(destination)
        staged.rename(destination)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=["preflight", "validate", "predict", "fit"])
    cli.add_argument("manifest", type=Path)
    cli.add_argument("--activity-id", help="New directory name under data_PL/output")
    args = cli.parse_args()
    try:
        manifest = args.manifest.resolve(strict=True)
        if args.mode == "preflight":
            issues = preflight(read_manifest(manifest), manifest.parent)
            if issues:
                cli.exit(2, "Configuration needs input:\n" + "\n".join(issues) + "\n")
            print("No missing file or unset configuration fields.")
            return
        config, data = load_manifest(manifest)
        if args.mode == "validate":
            print(f"Read {len(data)} observation(s), {len(config['models'])} model(s).")
            return
        if not args.activity_id or Path(args.activity_id).name != args.activity_id or args.activity_id in {".", ".."}:
            cli.error("predict/fit requires a new --activity-id directory name")
        destination = ROOT / "data_PL/output" / args.activity_id
        if destination.exists():
            cli.error(f"output already exists: {destination}")
        if args.mode == "fit":
            fit_checks(data)
        write_results(args.mode, manifest, config, data, destination)
        print(destination)
    except (ValueError, KeyError, TypeError, OSError, np.linalg.LinAlgError) as error:
        cli.error(str(error))


if __name__ == "__main__":
    main()
