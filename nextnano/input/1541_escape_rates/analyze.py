"""Catalogue completed Al controls and extract explicitly selected paths."""

import argparse
import hashlib
import json
import re
from pathlib import Path
from runpy import run_path

import numpy as np

INPUT = Path(__file__).resolve().parents[1]
OUTPUT = INPUT.parent / "output"
BANDS = {"electron": "Gamma", "hole": "kp6"}
ROUTES = {"QD:WL": ("QD", "WL"), "QD:GaN+": ("QD", "GaN"),
          "WL:GaN+": ("WL", "GaN"), "WL:GaN-": ("WL", "GaN")}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def select_path(reader, mesh, geometry, selection, origin_info, target_info):
    route, carrier = selection["route"], selection["carrier"]
    source_name, target_name = ROUTES[route]
    if origin_info[f"weight_{source_name}"] < selection.get("min_origin_weight", .5):
        raise ValueError(f"selected source state does not localize in {source_name}: {selection}")
    axes, material, conduction, valence = mesh
    x, y, z = axes
    g = geometry
    pitch = g["pitch_nm"]
    wl_bottom = pitch + g["AlGaN_nm"]
    wl_top = wl_bottom + g["WL_nm"]
    z_tip = wl_top + g["h_nm"]
    r2 = y[None, :, None]**2 + x[None, None, :]**2
    outside = r2 >= (g["D_nm"]/2 + 1.0)**2
    depth = z[:, None, None]

    def span(lo, hi):
        return np.broadcast_to((depth >= lo) & (depth < hi), material.shape)

    central = span(wl_bottom, 2*pitch)
    source = central & (material == {"QD": "QD_In18p85", "WL": "WL_In15"}[source_name])
    gan = material == "GaN"
    if route == "QD:WL":
        allowed = central
        target = (material == "WL_In15") & span(wl_bottom, wl_top) & outside
    elif route == "QD:GaN+":
        allowed = span(wl_top, 2*pitch)
        target = gan & span(z_tip, 2*pitch) & (r2 <= (g["D_nm"]/2)**2)
    elif route == "WL:GaN+":
        allowed = central
        target = gan & span(wl_top, 2*pitch) & outside
    else:
        allowed = span(pitch-2, wl_top)
        target = gan & span(pitch-2, pitch) & outside
    if not target.any():
        raise ValueError(f"{route}: no target cells. Check endpoint definitions and mesh.")
    seed = reader["choose_seed"](axes, source & allowed, origin_info["peak_xyz_nm"])
    sign = 1 if carrier == "electron" else -1
    potential = conduction if sign == 1 else -valence
    saddle, path = reader["minimax_path"](potential, allowed, target, seed)
    iz, iy, ix = path.T
    points = np.column_stack((x[ix], y[iy], z[iz]))
    levels = potential[iz, iy, ix]
    length = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    energy = sign * origin_info["energy_eV"]
    excess = levels - energy
    lhs, rhs = excess[:-1], excess[1:]
    above = (lhs > 0) & (rhs > 0)
    crossing = (lhs > 0) != (rhs > 0)
    fraction = above.astype(float)
    fraction[crossing] = np.maximum(lhs[crossing], rhs[crossing]) / np.abs(
        rhs[crossing]-lhs[crossing])
    receiving_gap = None
    if target_info is not None:
        if target_info[f"weight_{target_name}"] < selection.get("min_target_weight", .5):
            raise ValueError(f"receiving state does not localize in {target_name}: {selection}")
        peak = target_info["peak_xyz_nm"]
        peak_index = tuple(np.argmin(abs(axis-p)) for axis, p in zip(axes, peak))[::-1]
        if not target[peak_index]:
            raise ValueError(f"receiving state peak is outside the specified endpoint: {selection}")
        receiving_gap = sign * (target_info["energy_eV"] - origin_info["energy_eV"])
    return {
        "route": route, "carrier": carrier, "selection": selection,
        "origin": origin_info, "receiving": target_info,
        "carrier_origin_energy_eV": energy, "saddle_eV": saddle,
        "geometric_barrier_eV": max(0., saddle-energy), "receiving_gap_eV": receiving_gap,
        "above_origin_path_length_nm": float(np.diff(length) @ fraction),
        "path_xyz_nm": points.tolist(), "path_distance_nm": length.tolist(),
        "path_potential_eV": levels.tolist(), "path_materials": material[iz, iy, ix].tolist(),
        "target_cells": int(target.sum()), "path_domain_cells": int(allowed.sum()),
    }


def analyze(run_id, selection_file):
    source, output = INPUT / run_id, OUTPUT / run_id
    settings_path = source / "variants.json"
    settings = json.loads(settings_path.read_text(encoding="utf-8"))
    if digest(source / "params_snapshot.csv") != settings["params_sha256"]:
        raise ValueError("material snapshot digest mismatch")
    selection = json.loads(selection_file.read_text(encoding="utf-8")) if selection_file else {}
    if set(selection) - set(settings["cases"]):
        raise ValueError("path selection contains an unknown case")
    reader = run_path(str(OUTPUT / "2026-12-03_InGaN_QD_escape_optics/analyze.py"))
    verifier = run_path(str(OUTPUT / "2026-12-06_1541_QD_In_sensitivity/analyze.py"))
    checked, profiles, maps = {}, [], {}
    for name, case in settings["cases"].items():
        job = output / name
        if not (job / "copy_complete.txt").is_file() or not (job / "job_done.txt").is_file():
            raise ValueError(f"completed output required for {name}")
        if (digest(job / f"{name}.nnp") != case["sha256"]
                or digest(source / f"{name}.nnp") != case["sha256"]):
            raise ValueError(f"input digest mismatch for {name}")
        materials = {label: verifier["verified_qd_values"](
            job, label, expected, case["temperature_K"])
            for label, expected in case["materials"].items()}
        g = case["geometry"]
        q = job / "bias_00000/Quantum/active"
        catalogue = {}
        for carrier, band in BANDS.items():
            entries = {}
            for number, energy in reader["table"](q / band / "energy_spectrum_k00000.dat"):
                idx = int(number)
                axes, _, _, probability, info = reader["get_state"](q / band, idx, g)
                entries[idx] = {**info, "energy_eV": float(energy)}
                x, y, z = axes
                projection = np.sum(probability * reader["weights"](y)[None, :, None], axis=1)
                maps[f"{name}/{carrier}/{idx}/xz"] = projection
                maps[f"{name}/{carrier}/x_nm"] = x
                maps[f"{name}/{carrier}/z_nm"] = z
            catalogue[carrier] = entries
        checked[name] = {"materials": materials, "state_catalogue": catalogue,
                         "temperature_K": case["temperature_K"],
                         "al_fraction": case["al_fraction"], "input_sha256": case["sha256"],
                         "single_particle_transitions": reader["table"](
                             q / "Gamma_kp6/transition_energies_k00000.txt").tolist()}
        if name in selection:
            mesh = reader["device"](job)
            for route in selection[name]:
                states = catalogue[route["carrier"]]
                receiving = route.get("receiving_index")
                row = select_path(reader, mesh, g, route, states[route["origin_index"]],
                                  states[receiving] if receiving is not None else None)
                profiles.append({**row, "case": name, "temperature_K": case["temperature_K"],
                                 "al_fraction": case["al_fraction"]})
    filename = "paths.json" if selection_file else "catalogue.json"
    path = output / filename
    maps_path = output / "wavefunction_projections.npz"
    figure = output / "visualize" / ("paths.png" if selection_file else "state_catalogue.png")
    if path.exists() or figure.exists() or (not selection_file and maps_path.exists()):
        raise ValueError(f"analysis output already exists for {run_id}")
    record = {
        "run_id": run_id, "sample_id": settings["sample_id"], "variants_sha256": digest(settings_path),
        "params_sha256": settings["params_sha256"], "cases": checked, "paths": profiles,
        "selection_file": str(selection_file) if selection_file else None,
        "selection_sha256": digest(selection_file) if selection_file else None,
        "method": ("6-neighbor minimax of cell-averaged Ec or negative maximum Ev. "
                   "Target restricted by route; no periodic wrapping. Width is path length "
                   "above the start level with linear crossing interpolation."),
        "scale": "single-particle, no rate or optical assignment",
    }
    figure.parent.mkdir(exist_ok=True)
    plot(figure, checked, profiles)
    if not selection_file:
        np.savez_compressed(maps_path, **maps)
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False)+"\n",
                    encoding="utf-8")
    print(path)


def plot(path, catalogue, profiles):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, carrier in zip(axes, BANDS):
        if profiles:
            for item in (row for row in profiles if row["carrier"] == carrier):
                x = item["path_distance_nm"]
                energies = np.asarray(item["path_potential_eV"]) - item["carrier_origin_energy_eV"]
                ax.plot(x, energies, ".-", label=f"{item['case']} {item['route']}")
            ax.axhline(0, color="grey", ls="--")
            ax.set(xlabel="Distance along path (nm)", ylabel="Potential minus start (eV)")
            if any(row["carrier"] == carrier for row in profiles):
                ax.legend(fontsize=7)
        else:
            for i, (_, case) in enumerate(catalogue.items()):
                states = list(case["state_catalogue"][carrier].values())
                dots = ax.scatter([i] * len(states), [s["energy_eV"] for s in states],
                                  c=[s["weight_WL"] for s in states], vmin=0, vmax=1)
            ax.set_xticks(range(len(catalogue)), list(catalogue), rotation=45, ha="right")
            ax.set(ylabel="Native solver energy (eV)")
            fig.colorbar(dots, ax=ax, label="Probability in WL")
        ax.set_title(carrier.capitalize())
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run_id")
    cli.add_argument("--selection", type=Path)
    args = cli.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.run_id):
        cli.error("run ID must be a directory name")
    try:
        analyze(args.run_id, args.selection)
    except (KeyError, OSError, ValueError, AssertionError) as error:
        cli.error(str(error))


if __name__ == "__main__":
    main()
