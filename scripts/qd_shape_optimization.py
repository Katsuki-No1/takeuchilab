"""TEM-independent InGaN/GaN quantum-dot shape model with LOO validation.

The free-energy model optimizes truncated-cone QD height h and bottom diameter
D on AlGaN insertion layers. All model terms use SI units internally. TEM data
are retained only for final comparison and leave-one-out (LOO) calibration of
Delta_mu coefficients; TEM volumes and TEM shapes are not used by the
physics-only energy evaluator.
"""

from __future__ import annotations

import argparse
import warnings
from dataclasses import dataclass, replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution


ANGSTROM_TO_M = 1.0e-10
NM_TO_M = 1.0e-9
M_TO_NM = 1.0e9
M3_TO_NM3 = 1.0e27
GPA_TO_PA = 1.0e9
J_PER_EV = 1.602176634e-19
J_TO_EV = 1.0 / J_PER_EV
J_PER_M3_TO_GJ_PER_M3 = 1.0e-9


LATTICE_A_ANGSTROM = {
    "GaN": 3.189,
    "AlN": 3.112,
    "InN": 3.545,
}


ELASTIC_CONSTANTS_GPA = {
    "GaN": {"C11": 390.0, "C12": 145.0, "C13": 106.0, "C33": 398.0},
    "InN": {"C11": 223.0, "C12": 115.0, "C13": 92.0, "C33": 224.0},
    "AlN": {"C11": 410.0, "C12": 149.0, "C13": 99.0, "C33": 389.0},
}


TEM_SAMPLES = [
    {"sample": "Sample A", "x_Al": 0.0, "D_TEM_nm": 28.4, "h_TEM_nm": 2.89},
    {"sample": "Sample B", "x_Al": 0.1, "D_TEM_nm": 41.3, "h_TEM_nm": 4.40},
    {"sample": "Sample C", "x_Al": 0.2, "D_TEM_nm": 31.8, "h_TEM_nm": 3.79},
]


@dataclass(frozen=True)
class PhysicalParams:
    """TEM-independent material and phenomenological energy parameters."""

    y_In: float = 0.20
    top_ratio: float = 0.30
    gamma_side: float = 1.5
    gamma_top: float = 1.2
    gamma_interface: float = 0.2
    eta_max: float = 0.7
    AR0: float = 0.08
    eps_crit: float = 0.025
    defect_coeff: float = 5.0e10
    mu0: float = 2.0e8
    mu1: float = 1.0e9
    mu2: float = 3.0e9


@dataclass(frozen=True)
class GrowthParams:
    """TEM-independent growth-condition size scale."""

    V_supply0_nm3: float = 900.0
    supply1: float = 20.0
    supply2: float = -100.0
    k_supply_eV: float = 5_000.0


@dataclass(frozen=True)
class OptimizationBounds:
    """h-D grid search bounds."""

    h_min_nm: float = 1.5
    h_max_nm: float = 6.0
    D_min_nm: float = 15.0
    D_max_nm: float = 50.0
    AR_min: float = 0.05
    AR_max: float = 0.18
    n_h_grid: int = 151
    n_D_grid: int = 176


@dataclass(frozen=True)
class RuntimeConfig:
    """CLI/runtime choices."""

    mode: str
    output_dir: Path
    lambda_mu: float = 0.1
    mu_scale: float = 1.0e9
    mu_fit_span: float = 3.0e9
    de_maxiter: int = 24
    de_popsize: int = 8
    de_seed: int = 7


@dataclass(frozen=True)
class ModelConfig:
    """Complete configuration for one run."""

    physical: PhysicalParams
    growth: GrowthParams
    bounds: OptimizationBounds
    runtime: RuntimeConfig


@dataclass(frozen=True)
class BaseGrid:
    """Precomputed h-D grid where only Delta_mu changes during LOO fitting."""

    x_Al: float
    sample: str
    h_nm: np.ndarray
    D_nm: np.ndarray
    AR: np.ndarray
    volume_m3: np.ndarray
    volume_nm3: np.ndarray
    A_side_m2: np.ndarray
    A_top_m2: np.ndarray
    A_base_m2: np.ndarray
    base_without_mu_J: np.ndarray
    E_surface_J: np.ndarray
    E_relax_J: np.ndarray
    E_defect_J: np.ndarray
    E_supply_penalty_J: np.ndarray
    eta_relax: np.ndarray
    V_supply_m3: float
    V_supply_nm3: float
    strain: dict[str, float]


def vegard_lattice_constant(
    binary_A: float,
    binary_B: float,
    composition: float,
) -> float:
    """Return Vegard-interpolated value in the same unit as the inputs."""
    if not 0.0 <= composition <= 1.0:
        raise ValueError("composition must be between 0 and 1.")
    return (1.0 - composition) * binary_A + composition * binary_B


def interpolate_elastic_constants(y_In: float) -> dict[str, float]:
    """Return InGaN elastic constants in Pa by GaN/InN Vegard interpolation."""
    if not 0.0 <= y_In <= 1.0:
        raise ValueError("y_In must be between 0 and 1.")
    elastic_gan = ELASTIC_CONSTANTS_GPA["GaN"]
    elastic_inn = ELASTIC_CONSTANTS_GPA["InN"]
    return {
        key: vegard_lattice_constant(elastic_gan[key], elastic_inn[key], y_In)
        * GPA_TO_PA
        for key in ("C11", "C12", "C13", "C33")
    }


def biaxial_modulus(C11: float, C12: float, C13: float, C33: float) -> float:
    """Return wurtzite biaxial modulus M in Pa."""
    if C33 <= 0.0:
        raise ValueError("C33 must be positive.")
    return C11 + C12 - 2.0 * C13**2 / C33


def strain_parallel(a_layer: float, a_dot: float) -> float:
    """Return in-plane strain using lattice constants in consistent units."""
    if a_dot <= 0.0:
        raise ValueError("a_dot must be positive.")
    return (a_layer - a_dot) / a_dot


def elastic_energy_density(M: float, eps_parallel: float) -> float:
    """Return elastic strain energy density in J/m^3 because Pa = J/m^3."""
    if M < 0.0:
        raise ValueError("M must be non-negative.")
    return M * eps_parallel**2


def relaxation_factor(
    AR: float | np.ndarray,
    eta_max: float,
    AR0: float,
) -> float | np.ndarray:
    """Return eta(AR) = eta_max * (1 - exp(-AR / AR0))."""
    AR_array = np.asarray(AR, dtype=float)
    if np.any(AR_array < 0.0):
        raise ValueError("AR must be non-negative.")
    if eta_max < 0.0:
        raise ValueError("eta_max must be non-negative.")
    if AR0 <= 0.0:
        raise ValueError("AR0 must be positive.")
    return eta_max * (1.0 - np.exp(-AR_array / AR0))


def truncated_cone_geometry_from_h_D(
    h_nm: float | np.ndarray,
    D_nm: float | np.ndarray,
    top_ratio: float,
) -> dict[str, float | np.ndarray]:
    """Return truncated-cone geometry from h and D.

    Inputs are in nm. Returned length, area, and volume values are SI units.
    """
    h_m = np.asarray(h_nm, dtype=float) * NM_TO_M
    D_m = np.asarray(D_nm, dtype=float) * NM_TO_M
    if np.any(h_m <= 0.0) or np.any(D_m <= 0.0):
        raise ValueError("h_nm and D_nm must be positive.")
    if top_ratio < 0.0:
        raise ValueError("top_ratio must be non-negative.")

    D_top_m = top_ratio * D_m
    R_bottom_m = D_m / 2.0
    R_top_m = D_top_m / 2.0
    slant_m = np.sqrt((R_bottom_m - R_top_m) ** 2 + h_m**2)

    volume_m3 = np.pi * h_m / 12.0 * (D_m**2 + D_m * D_top_m + D_top_m**2)
    A_side_m2 = np.pi * (R_bottom_m + R_top_m) * slant_m
    A_top_m2 = np.pi * R_top_m**2
    A_base_m2 = np.pi * R_bottom_m**2

    return {
        "h_m": h_m,
        "D_m": D_m,
        "D_top_m": D_top_m,
        "R_bottom_m": R_bottom_m,
        "R_top_m": R_top_m,
        "slant_m": slant_m,
        "volume_m3": volume_m3,
        "A_side_m2": A_side_m2,
        "A_top_m2": A_top_m2,
        "A_base_m2": A_base_m2,
    }


def tem_volume_nm3(sample: dict[str, float | str], top_ratio: float) -> float:
    """Return TEM-derived truncated-cone volume in nm^3 for comparison only."""
    geom = truncated_cone_geometry_from_h_D(
        float(sample["h_TEM_nm"]),
        float(sample["D_TEM_nm"]),
        top_ratio,
    )
    return float(np.asarray(geom["volume_m3"]) * M3_TO_NM3)


def lattice_constants_for_x(x_Al: float, y_In: float) -> tuple[float, float]:
    """Return (a_AlGaN, a_InGaN) in Angstrom."""
    if not 0.0 <= x_Al <= 1.0:
        raise ValueError("x_Al must be between 0 and 1.")
    a_GaN = LATTICE_A_ANGSTROM["GaN"]
    a_AlN = LATTICE_A_ANGSTROM["AlN"]
    a_InN = LATTICE_A_ANGSTROM["InN"]
    a_AlGaN_A = a_GaN if np.isclose(x_Al, 0.0) else vegard_lattice_constant(
        a_GaN,
        a_AlN,
        x_Al,
    )
    a_InGaN_A = vegard_lattice_constant(a_GaN, a_InN, y_In)
    return a_AlGaN_A, a_InGaN_A


def strain_state_for_x(x_Al: float, physical: PhysicalParams) -> dict[str, float]:
    """Return lattice, strain, biaxial modulus, and elastic energy density."""
    a_AlGaN_A, a_InGaN_A = lattice_constants_for_x(x_Al, physical.y_In)
    eps_parallel = strain_parallel(
        a_AlGaN_A * ANGSTROM_TO_M,
        a_InGaN_A * ANGSTROM_TO_M,
    )
    elastic = interpolate_elastic_constants(physical.y_In)
    M = biaxial_modulus(
        elastic["C11"],
        elastic["C12"],
        elastic["C13"],
        elastic["C33"],
    )
    u_el = elastic_energy_density(M, eps_parallel)
    return {
        "a_AlGaN_A": a_AlGaN_A,
        "a_InGaN_A": a_InGaN_A,
        "eps_parallel": eps_parallel,
        "M_Pa": M,
        "u_el_J_per_m3": u_el,
    }


def delta_mu_density(x_Al: float, physical: PhysicalParams) -> float:
    """Return Delta_mu(x) = mu0 + mu1*x - mu2*x^2 in J/m^3."""
    return physical.mu0 + physical.mu1 * x_Al - physical.mu2 * x_Al**2


def v_supply_nm3(x_Al: float, growth: GrowthParams) -> float:
    """Return TEM-independent supply volume scale V_supply(x) in nm^3."""
    scale = 1.0 + growth.supply1 * x_Al + growth.supply2 * x_Al**2
    if scale <= 0.0:
        raise ValueError(
            f"V_supply scale is non-positive for x={x_Al}: {scale}. "
            "Adjust V_supply0_nm3/supply1/supply2.",
        )
    return growth.V_supply0_nm3 * scale


def build_base_grid_for_x(
    x_Al: float,
    sample_name: str,
    physical: PhysicalParams,
    growth: GrowthParams,
    bounds: OptimizationBounds,
) -> BaseGrid:
    """Precompute all h-D terms except the Delta_mu contribution."""
    h_values_nm = np.linspace(bounds.h_min_nm, bounds.h_max_nm, bounds.n_h_grid)
    D_values_nm = np.linspace(bounds.D_min_nm, bounds.D_max_nm, bounds.n_D_grid)
    H_nm, D_nm = np.meshgrid(h_values_nm, D_values_nm, indexing="ij")
    AR = H_nm / D_nm
    mask = (AR >= bounds.AR_min) & (AR <= bounds.AR_max)
    if not np.any(mask):
        raise ValueError("No valid h-D grid points inside the AR window.")

    h_eval_nm = H_nm[mask]
    D_eval_nm = D_nm[mask]
    AR_eval = AR[mask]
    geom = truncated_cone_geometry_from_h_D(
        h_eval_nm,
        D_eval_nm,
        physical.top_ratio,
    )
    strain = strain_state_for_x(x_Al, physical)
    volume_m3 = np.asarray(geom["volume_m3"])
    volume_nm3 = volume_m3 * M3_TO_NM3
    A_side_m2 = np.asarray(geom["A_side_m2"])
    A_top_m2 = np.asarray(geom["A_top_m2"])
    A_base_m2 = np.asarray(geom["A_base_m2"])

    E_surface_J = (
        physical.gamma_side * A_side_m2
        + physical.gamma_top * A_top_m2
        + physical.gamma_interface * A_base_m2
    )
    eta = relaxation_factor(AR_eval, physical.eta_max, physical.AR0)
    E_relax_J = eta * strain["u_el_J_per_m3"] * volume_m3
    strain_excess = max(0.0, abs(strain["eps_parallel"]) - physical.eps_crit)
    E_defect_J = physical.defect_coeff * strain_excess**2 * volume_m3

    V_supply_nm3 = v_supply_nm3(x_Al, growth)
    V_supply_m3 = V_supply_nm3 * 1.0e-27
    E_supply_penalty_J = (
        growth.k_supply_eV
        * J_PER_EV
        * ((volume_m3 - V_supply_m3) / V_supply_m3) ** 2
    )
    base_without_mu_J = E_surface_J - E_relax_J + E_defect_J + E_supply_penalty_J

    return BaseGrid(
        x_Al=x_Al,
        sample=sample_name,
        h_nm=h_eval_nm,
        D_nm=D_eval_nm,
        AR=AR_eval,
        volume_m3=volume_m3,
        volume_nm3=volume_nm3,
        A_side_m2=A_side_m2,
        A_top_m2=A_top_m2,
        A_base_m2=A_base_m2,
        base_without_mu_J=base_without_mu_J,
        E_surface_J=E_surface_J,
        E_relax_J=E_relax_J,
        E_defect_J=E_defect_J,
        E_supply_penalty_J=E_supply_penalty_J,
        eta_relax=np.asarray(eta),
        V_supply_m3=V_supply_m3,
        V_supply_nm3=V_supply_nm3,
        strain=strain,
    )


def optimum_from_base_grid(
    base: BaseGrid,
    physical: PhysicalParams,
    bounds: OptimizationBounds,
    warn: bool = True,
) -> tuple[dict[str, float | str | bool], pd.DataFrame]:
    """Return optimum row and full scan for a precomputed grid."""
    delta_mu = delta_mu_density(base.x_Al, physical)
    E_mu_J = delta_mu * base.volume_m3
    DeltaG_J = base.base_without_mu_J - E_mu_J
    idx_min = int(np.argmin(DeltaG_J))
    flags = boundary_flags(
        h_nm=float(base.h_nm[idx_min]),
        D_nm=float(base.D_nm[idx_min]),
        AR=float(base.AR[idx_min]),
        bounds=bounds,
    )
    if warn:
        warn_if_boundary(base.sample, base.x_Al, flags)

    scan = base_grid_to_dataframe(base, physical)
    row = scan.iloc[idx_min].to_dict()
    row.update(flags)
    return row, scan


def base_grid_to_dataframe(base: BaseGrid, physical: PhysicalParams) -> pd.DataFrame:
    """Convert precomputed grid into a detailed scan DataFrame."""
    delta_mu = delta_mu_density(base.x_Al, physical)
    E_mu_J = delta_mu * base.volume_m3
    DeltaG_J = base.base_without_mu_J - E_mu_J
    strain = base.strain
    return pd.DataFrame(
        {
            "sample": base.sample,
            "x_Al": base.x_Al,
            "a_AlGaN_A": strain["a_AlGaN_A"],
            "a_InGaN_A": strain["a_InGaN_A"],
            "eps_parallel": strain["eps_parallel"],
            "eps_parallel_percent": 100.0 * strain["eps_parallel"],
            "M_GPa": strain["M_Pa"] / GPA_TO_PA,
            "u_el_J_per_m3": strain["u_el_J_per_m3"],
            "u_el_GJ_per_m3": strain["u_el_J_per_m3"] * J_PER_M3_TO_GJ_PER_M3,
            "delta_mu_J_per_m3": delta_mu,
            "h_nm": base.h_nm,
            "D_nm": base.D_nm,
            "AR": base.AR,
            "volume_m3": base.volume_m3,
            "volume_nm3": base.volume_nm3,
            "V_supply_nm3": base.V_supply_nm3,
            "A_side_m2": base.A_side_m2,
            "A_top_m2": base.A_top_m2,
            "A_base_m2": base.A_base_m2,
            "eta_relax": base.eta_relax,
            "E_surface_J": base.E_surface_J,
            "E_relax_J": base.E_relax_J,
            "E_mu_J": E_mu_J,
            "E_defect_J": base.E_defect_J,
            "E_supply_penalty_J": base.E_supply_penalty_J,
            "DeltaG_J": DeltaG_J,
            "E_surface_eV_per_dot": base.E_surface_J * J_TO_EV,
            "E_relax_eV_per_dot": base.E_relax_J * J_TO_EV,
            "E_mu_eV_per_dot": E_mu_J * J_TO_EV,
            "E_defect_eV_per_dot": base.E_defect_J * J_TO_EV,
            "E_supply_penalty_eV_per_dot": base.E_supply_penalty_J * J_TO_EV,
            "DeltaG_eV_per_dot": DeltaG_J * J_TO_EV,
            "signed_E_relax_eV_per_dot": -base.E_relax_J * J_TO_EV,
            "signed_E_mu_eV_per_dot": -E_mu_J * J_TO_EV,
        }
    )


def boundary_flags(
    h_nm: float,
    D_nm: float,
    AR: float,
    bounds: OptimizationBounds,
) -> dict[str, bool | str]:
    """Return boundary diagnostics for the optimum point."""
    h_tol = max(0.5 * (bounds.h_max_nm - bounds.h_min_nm) / (bounds.n_h_grid - 1), 1e-9)
    D_tol = max(0.5 * (bounds.D_max_nm - bounds.D_min_nm) / (bounds.n_D_grid - 1), 1e-9)
    AR_tol = max(0.5 / min(bounds.n_h_grid, bounds.n_D_grid), 1.0e-4)
    values = {
        "h_lower_boundary": h_nm <= bounds.h_min_nm + h_tol,
        "h_upper_boundary": h_nm >= bounds.h_max_nm - h_tol,
        "D_lower_boundary": D_nm <= bounds.D_min_nm + D_tol,
        "D_upper_boundary": D_nm >= bounds.D_max_nm - D_tol,
        "AR_lower_boundary": AR <= bounds.AR_min + AR_tol,
        "AR_upper_boundary": AR >= bounds.AR_max - AR_tol,
    }
    messages = []
    if values["h_lower_boundary"]:
        messages.append("h lower")
    if values["h_upper_boundary"]:
        messages.append("h upper")
    if values["D_lower_boundary"]:
        messages.append("D lower")
    if values["D_upper_boundary"]:
        messages.append("D upper")
    if values["AR_lower_boundary"]:
        messages.append("AR lower")
    if values["AR_upper_boundary"]:
        messages.append("AR upper")
    values["any_boundary_warning"] = bool(messages)
    values["boundary_flags"] = ", ".join(messages) if messages else "none"
    return values


def warn_if_boundary(
    sample_name: str,
    x_Al: float,
    flags: dict[str, bool | str],
) -> None:
    """Emit explicit warnings for boundary optima."""
    names = [
        ("h_lower_boundary", "h is at lower boundary"),
        ("h_upper_boundary", "h is at upper boundary"),
        ("D_lower_boundary", "D is at lower boundary"),
        ("D_upper_boundary", "D is at upper boundary"),
        ("AR_lower_boundary", "AR is at lower boundary"),
        ("AR_upper_boundary", "AR is at upper boundary"),
    ]
    for key, message in names:
        if flags[key]:
            warnings.warn(
                f"WARNING: {sample_name} x={x_Al:.1f} optimum {message}. "
                "The model does not have an internal minimum.",
                RuntimeWarning,
                stacklevel=2,
            )


def optimize_shape_for_x(
    x_Al: float,
    sample_name: str,
    physical: PhysicalParams,
    growth: GrowthParams,
    bounds: OptimizationBounds,
    warn: bool = True,
) -> tuple[dict[str, float | str | bool], pd.DataFrame, BaseGrid]:
    """Optimize h and D for a single x_Al without using TEM data."""
    base = build_base_grid_for_x(x_Al, sample_name, physical, growth, bounds)
    row, scan = optimum_from_base_grid(base, physical, bounds, warn=warn)
    row["sample"] = sample_name
    row["x_Al"] = x_Al
    return row, scan, base


def compare_with_tem(summary: pd.DataFrame, physical: PhysicalParams) -> pd.DataFrame:
    """Attach TEM columns and residuals to a prediction table."""
    tem = pd.DataFrame(TEM_SAMPLES)
    tem["AR_TEM"] = tem["h_TEM_nm"] / tem["D_TEM_nm"]
    tem["V_TEM_nm3"] = tem.apply(
        lambda row: tem_volume_nm3(row.to_dict(), physical.top_ratio),
        axis=1,
    )
    merged = summary.merge(
        tem[["sample", "D_TEM_nm", "h_TEM_nm", "AR_TEM", "V_TEM_nm3"]],
        on="sample",
        how="left",
    )
    merged["residual_h_TEM_minus_model_nm"] = merged["h_TEM_nm"] - merged["h_nm"]
    merged["residual_D_TEM_minus_model_nm"] = merged["D_TEM_nm"] - merged["D_nm"]
    merged["residual_AR_TEM_minus_model"] = merged["AR_TEM"] - merged["AR"]
    merged["ratio_h_model_over_TEM"] = merged["h_nm"] / merged["h_TEM_nm"]
    merged["ratio_D_model_over_TEM"] = merged["D_nm"] / merged["D_TEM_nm"]
    merged["ratio_AR_model_over_TEM"] = merged["AR"] / merged["AR_TEM"]
    return merged


def run_physics_only(config: ModelConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run TEM-independent physics-only prediction for all sample x values."""
    rows = []
    scans = []
    for sample in TEM_SAMPLES:
        row, scan, _ = optimize_shape_for_x(
            x_Al=float(sample["x_Al"]),
            sample_name=str(sample["sample"]),
            physical=config.physical,
            growth=config.growth,
            bounds=config.bounds,
            warn=True,
        )
        rows.append(row)
        scans.append(scan)
    summary = pd.DataFrame(rows).sort_values("x_Al").reset_index(drop=True)
    summary = compare_with_tem(summary, config.physical)
    scan = pd.concat(scans, ignore_index=True)

    out = config.runtime.output_dir
    out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out / "physics_only_summary.csv", index=False)
    scan.to_csv(out / "physics_only_energy_scan.csv", index=False)
    write_parameter_sources(out / "parameter_sources.csv", config)
    plot_physics_outputs(summary, scan, out)
    print_summary_table(summary, title="Physics-only shape prediction")
    print_physics_diagnostics(summary)
    return summary, scan


def precompute_base_grids(config: ModelConfig) -> dict[str, BaseGrid]:
    """Precompute one grid per sample label for fast LOO fitting."""
    grids = {}
    for sample in TEM_SAMPLES:
        grids[str(sample["sample"])] = build_base_grid_for_x(
            x_Al=float(sample["x_Al"]),
            sample_name=str(sample["sample"]),
            physical=config.physical,
            growth=config.growth,
            bounds=config.bounds,
        )
    return grids


def prediction_from_base_grid(
    base: BaseGrid,
    physical: PhysicalParams,
    bounds: OptimizationBounds,
    warn: bool = False,
) -> dict[str, float | str | bool]:
    """Return optimum prediction row from a precomputed grid."""
    row, _ = optimum_from_base_grid(base, physical, bounds, warn=warn)
    row["sample"] = base.sample
    row["x_Al"] = base.x_Al
    return row


def fit_mu_for_fold(
    train_samples: list[str],
    grids: dict[str, BaseGrid],
    config: ModelConfig,
) -> tuple[PhysicalParams, float]:
    """Fit mu0/mu1/mu2 using only the training samples' TEM data."""
    default_mu = np.array(
        [config.physical.mu0, config.physical.mu1, config.physical.mu2],
        dtype=float,
    )
    tem_by_sample = {str(sample["sample"]): sample for sample in TEM_SAMPLES}

    def objective(mu_values: np.ndarray) -> float:
        physical = replace(
            config.physical,
            mu0=float(mu_values[0]),
            mu1=float(mu_values[1]),
            mu2=float(mu_values[2]),
        )
        losses = []
        for sample_name in train_samples:
            pred = prediction_from_base_grid(
                grids[sample_name],
                physical,
                config.bounds,
                warn=False,
            )
            tem = tem_by_sample[sample_name]
            h_tem = float(tem["h_TEM_nm"])
            D_tem = float(tem["D_TEM_nm"])
            AR_tem = h_tem / D_tem
            losses.append(
                np.log(float(pred["h_nm"]) / h_tem) ** 2
                + np.log(float(pred["D_nm"]) / D_tem) ** 2
                + 0.5 * np.log(float(pred["AR"]) / AR_tem) ** 2
            )
        data_loss = float(np.mean(losses))
        regularization = config.runtime.lambda_mu * float(
            np.sum(((mu_values - default_mu) / config.runtime.mu_scale) ** 2),
        )
        return data_loss + regularization

    span = config.runtime.mu_fit_span
    fit_bounds = [(value - span, value + span) for value in default_mu]
    result = differential_evolution(
        objective,
        bounds=fit_bounds,
        seed=config.runtime.de_seed,
        maxiter=config.runtime.de_maxiter,
        popsize=config.runtime.de_popsize,
        polish=True,
        updating="immediate",
        workers=1,
        tol=1.0e-4,
    )
    fit = result.x
    physical_fit = replace(
        config.physical,
        mu0=float(fit[0]),
        mu1=float(fit[1]),
        mu2=float(fit[2]),
    )
    return physical_fit, float(result.fun)


def run_leave_one_out(config: ModelConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run AB->C, AC->B, and BC->A leave-one-out validation."""
    out = config.runtime.output_dir
    out.mkdir(parents=True, exist_ok=True)
    grids = precompute_base_grids(config)
    folds = [
        ("AB->C", ["Sample A", "Sample B"], "Sample C"),
        ("AC->B", ["Sample A", "Sample C"], "Sample B"),
        ("BC->A", ["Sample B", "Sample C"], "Sample A"),
    ]

    prediction_rows = []
    fold_rows = []
    for fold_name, train_samples, heldout_sample in folds:
        physical_fit, train_loss = fit_mu_for_fold(train_samples, grids, config)
        fold_predictions = []
        for sample in TEM_SAMPLES:
            sample_name = str(sample["sample"])
            pred = prediction_from_base_grid(
                grids[sample_name],
                physical_fit,
                config.bounds,
                warn=False,
            )
            pred["fold"] = fold_name
            pred["train_samples"] = ",".join(train_samples)
            pred["heldout_sample"] = heldout_sample
            pred["prediction_role"] = (
                "heldout" if sample_name == heldout_sample else "train"
            )
            pred["mu0_fit"] = physical_fit.mu0
            pred["mu1_fit"] = physical_fit.mu1
            pred["mu2_fit"] = physical_fit.mu2
            fold_predictions.append(pred)

        fold_df = compare_with_tem(pd.DataFrame(fold_predictions), physical_fit)
        prediction_rows.append(fold_df)
        heldout = fold_df.loc[fold_df["sample"] == heldout_sample].iloc[0]
        ac_to_b = fold_name == "AC->B"
        predicted_B_largest_h = bool(
            ac_to_b
            and fold_df.loc[fold_df["sample"] == "Sample B", "h_nm"].iloc[0]
            > fold_df.loc[fold_df["sample"] != "Sample B", "h_nm"].max()
        )
        predicted_B_largest_D = bool(
            ac_to_b
            and fold_df.loc[fold_df["sample"] == "Sample B", "D_nm"].iloc[0]
            > fold_df.loc[fold_df["sample"] != "Sample B", "D_nm"].max()
        )
        fold_rows.append(
            {
                "fold": fold_name,
                "train_samples": ",".join(train_samples),
                "heldout_sample": heldout_sample,
                "train_loss": train_loss,
                "mu0_fit": physical_fit.mu0,
                "mu1_fit": physical_fit.mu1,
                "mu2_fit": physical_fit.mu2,
                "heldout_h_error": heldout["h_nm"] - heldout["h_TEM_nm"],
                "heldout_D_error": heldout["D_nm"] - heldout["D_TEM_nm"],
                "heldout_AR_error": heldout["AR"] - heldout["AR_TEM"],
                "heldout_h_ratio": heldout["h_nm"] / heldout["h_TEM_nm"],
                "heldout_D_ratio": heldout["D_nm"] / heldout["D_TEM_nm"],
                "heldout_AR_ratio": heldout["AR"] / heldout["AR_TEM"],
                "heldout_boundary_flags": heldout["boundary_flags"],
                "heldout_any_boundary_warning": heldout["any_boundary_warning"],
                "predicted_B_largest_h": predicted_B_largest_h,
                "predicted_B_largest_D": predicted_B_largest_D,
            }
        )

    predictions = pd.concat(prediction_rows, ignore_index=True)
    fold_summary = pd.DataFrame(fold_rows)
    predictions.to_csv(out / "loo_predictions.csv", index=False)
    fold_summary.to_csv(out / "loo_fold_summary.csv", index=False)
    write_parameter_sources(out / "parameter_sources.csv", config)
    plot_loo_outputs(predictions, fold_summary, out, config.physical)
    print_loo_diagnostics(fold_summary, predictions)
    return fold_summary, predictions


def write_parameter_sources(output_path: Path, config: ModelConfig) -> None:
    """Save parameter values and source notes."""
    rows = [
        ("lattice", "a_GaN", LATTICE_A_ANGSTROM["GaN"], "Angstrom", "default material constant"),
        ("lattice", "a_AlN", LATTICE_A_ANGSTROM["AlN"], "Angstrom", "default material constant"),
        ("lattice", "a_InN", LATTICE_A_ANGSTROM["InN"], "Angstrom", "default material constant"),
        ("elastic", "GaN Cij", "see script constants", "GPa", "default material constant"),
        ("elastic", "InN Cij", "see script constants", "GPa", "default material constant"),
        ("physical", "gamma_side", config.physical.gamma_side, "J/m^2", "user/model default, not TEM fit"),
        ("physical", "gamma_top", config.physical.gamma_top, "J/m^2", "user/model default, not TEM fit"),
        ("physical", "gamma_interface", config.physical.gamma_interface, "J/m^2", "user/model default, not TEM fit"),
        ("physical", "eta_max", config.physical.eta_max, "dimensionless", "user/model default, not TEM fit"),
        ("physical", "AR0", config.physical.AR0, "dimensionless", "user/model default, not TEM fit"),
        ("physical", "eps_crit", config.physical.eps_crit, "dimensionless", "user/model default, not TEM fit"),
        ("physical", "defect_coeff", config.physical.defect_coeff, "J/m^3", "user/model default, not TEM fit"),
        ("physical", "mu0", config.physical.mu0, "J/m^3", "physics-only default; LOO fit target"),
        ("physical", "mu1", config.physical.mu1, "J/m^3", "physics-only default; LOO fit target"),
        ("physical", "mu2", config.physical.mu2, "J/m^3", "physics-only default; LOO fit target"),
        ("growth", "V_supply0_nm3", config.growth.V_supply0_nm3, "nm^3", "growth-condition prior, not TEM-derived"),
        ("growth", "supply1", config.growth.supply1, "dimensionless", "growth-condition prior, not TEM-derived"),
        ("growth", "supply2", config.growth.supply2, "dimensionless", "growth-condition prior, not TEM-derived"),
        ("growth", "k_supply_eV", config.growth.k_supply_eV, "eV/dot", "growth-condition prior, not TEM-derived"),
    ]
    pd.DataFrame(
        rows,
        columns=["group", "parameter", "value", "unit", "source_note"],
    ).to_csv(output_path, index=False)


def energy_profile_vs_AR(scan: pd.DataFrame, n_bins: int = 80) -> pd.DataFrame:
    """Return min DeltaG profile versus AR for each sample using AR bins."""
    bins = np.linspace(float(scan["AR"].min()), float(scan["AR"].max()), n_bins + 1)
    frames = []
    for sample, group in scan.groupby("sample", sort=False):
        local = group.copy()
        local["AR_bin"] = pd.cut(
            local["AR"],
            bins=bins,
            include_lowest=True,
            labels=False,
        )
        local = local.dropna(subset=["AR_bin"])
        idx = local.groupby("AR_bin")["DeltaG_eV_per_dot"].idxmin()
        prof = local.loc[idx].sort_values("AR_bin").copy()
        prof["AR_profile"] = [
            0.5 * (bins[int(i)] + bins[int(i) + 1]) for i in prof["AR_bin"]
        ]
        prof["sample"] = sample
        frames.append(prof)
    return pd.concat(frames, ignore_index=True)


def plot_physics_outputs(summary: pd.DataFrame, scan: pd.DataFrame, out: Path) -> None:
    """Save physics-only output figures."""
    setup_plot_style()
    save_strain_plots(summary, out)
    save_physics_comparison_plot(summary, out / "physics_only_comparison_with_TEM.png")
    save_energy_vs_AR_plots(scan, out)
    save_deltaG_difference_vs_AR(scan, out)
    save_shape_plots(summary, out)
    save_energy_contours(summary, scan, out)
    save_component_plot(summary, out)
    save_residual_plots(summary, out)


def setup_plot_style() -> None:
    """Set consistent Matplotlib style."""
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 200,
            "axes.grid": True,
            "grid.alpha": 0.30,
        },
    )


def save_strain_plots(summary: pd.DataFrame, out: Path) -> None:
    """Save strain and elastic energy density plots."""
    fig, ax = plt.subplots(figsize=(6.0, 4.2))
    ax.plot(summary["x_Al"], summary["eps_parallel_percent"], marker="o")
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_xlabel("Al composition x")
    ax.set_ylabel("In-plane strain epsilon_parallel (%)")
    ax.set_title("In-plane strain vs Al composition")
    fig.tight_layout()
    fig.savefig(out / "strain_vs_Al.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.0, 4.2))
    ax.plot(summary["x_Al"], summary["u_el_GJ_per_m3"], marker="o")
    ax.set_xlabel("Al composition x")
    ax.set_ylabel("Elastic energy density (GJ/m^3)")
    ax.set_title("Elastic strain energy density vs Al composition")
    fig.tight_layout()
    fig.savefig(out / "elastic_energy_density_vs_Al.png")
    plt.close(fig)


def save_physics_comparison_plot(summary: pd.DataFrame, output_path: Path) -> None:
    """Save model/TEM comparison for physics-only predictions."""
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.8), sharex=True)
    comparisons = [
        ("h_nm", "h_TEM_nm", "Height h (nm)"),
        ("D_nm", "D_TEM_nm", "Diameter D (nm)"),
        ("AR", "AR_TEM", "Aspect ratio h/D"),
    ]
    for ax, (model_col, tem_col, ylabel) in zip(axes, comparisons, strict=True):
        ax.plot(summary["x_Al"], summary[model_col], marker="o", label="Physics-only")
        ax.plot(summary["x_Al"], summary[tem_col], marker="s", linestyle="--", label="TEM comparison")
        ax.set_xlabel("Al composition x")
        ax.set_ylabel(ylabel)
        ax.legend()
    fig.suptitle("Physics-only prediction compared with TEM")
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def save_energy_vs_AR_plots(scan: pd.DataFrame, out: Path) -> None:
    """Save relative and absolute profiled DeltaG versus AR."""
    profile = energy_profile_vs_AR(scan)
    fig, ax = plt.subplots(figsize=(6.6, 4.4))
    for sample, group in profile.groupby("sample", sort=False):
        rel = group["DeltaG_eV_per_dot"] - group["DeltaG_eV_per_dot"].min()
        ax.plot(group["AR_profile"], rel, label=sample)
    ax.set_xlabel("Aspect ratio AR = h / D")
    ax.set_ylabel("DeltaG - min(DeltaG) (eV/dot)")
    ax.set_title("Relative energy profile vs AR")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "energy_vs_AR.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.6, 4.4))
    for sample, group in profile.groupby("sample", sort=False):
        ax.plot(group["AR_profile"], group["DeltaG_eV_per_dot"], label=sample)
    ax.set_xlabel("Aspect ratio AR = h / D")
    ax.set_ylabel("DeltaG (eV/dot)")
    ax.set_title("Absolute energy profile vs AR")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "energy_vs_AR_absolute.png")
    plt.close(fig)


def save_deltaG_difference_vs_AR(scan: pd.DataFrame, out: Path) -> None:
    """Save DeltaG_x(AR) - DeltaG_x=0(AR)."""
    profile = energy_profile_vs_AR(scan)
    pivot = profile.pivot_table(
        index="AR_profile",
        columns="x_Al",
        values="DeltaG_eV_per_dot",
        aggfunc="min",
    ).sort_index()
    if 0.0 not in pivot.columns:
        return
    fig, ax = plt.subplots(figsize=(6.6, 4.4))
    baseline = pivot[0.0]
    for x_Al in pivot.columns:
        if np.isclose(float(x_Al), 0.0):
            continue
        ax.plot(pivot.index, pivot[x_Al] - baseline, label=f"x={x_Al:g} - x=0")
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_xlabel("Aspect ratio AR = h / D")
    ax.set_ylabel("DeltaG_x(AR) - DeltaG_x=0(AR) (eV/dot)")
    ax.set_title("Al-dependent energy shift vs AR")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "deltaG_difference_vs_AR.png")
    plt.close(fig)


def save_shape_plots(summary: pd.DataFrame, out: Path) -> None:
    """Save optimized h, D, AR, and V versus x."""
    fig, axes = plt.subplots(4, 1, figsize=(6.4, 9.8), sharex=True)
    axes[0].plot(summary["x_Al"], summary["h_nm"], marker="o")
    axes[0].set_ylabel("Optimal h (nm)")
    axes[1].plot(summary["x_Al"], summary["D_nm"], marker="s", color="tab:orange")
    axes[1].set_ylabel("Optimal D (nm)")
    axes[2].plot(summary["x_Al"], summary["AR"], marker="^", color="tab:green")
    axes[2].set_ylabel("Optimal h/D")
    axes[3].plot(summary["x_Al"], summary["volume_nm3"], marker="d", color="tab:red")
    axes[3].set_xlabel("Al composition x")
    axes[3].set_ylabel("Optimal V (nm^3)")
    fig.suptitle("Physics-only optimized shape vs Al composition")
    fig.tight_layout()
    fig.savefig(out / "optimal_h_D_AR_vs_Al.png")
    plt.close(fig)


def save_energy_contours(summary: pd.DataFrame, scan: pd.DataFrame, out: Path) -> None:
    """Save h-D energy contour plots for each sample."""
    for sample, group in scan.groupby("sample", sort=False):
        pivot = group.pivot_table(
            index="h_nm",
            columns="D_nm",
            values="DeltaG_eV_per_dot",
            aggfunc="min",
        ).sort_index()
        h_values = pivot.index.to_numpy(dtype=float)
        D_values = pivot.columns.to_numpy(dtype=float)
        Z = pivot.to_numpy(dtype=float)
        Z_rel = Z - np.nanmin(Z)

        row = summary.loc[summary["sample"] == sample].iloc[0]
        fig, ax = plt.subplots(figsize=(6.2, 4.8))
        contour = ax.contourf(D_values, h_values, Z_rel, levels=24, cmap="viridis")
        cbar = fig.colorbar(contour, ax=ax)
        cbar.set_label("DeltaG - min(DeltaG) (eV/dot)")
        ax.scatter(
            row["D_nm"],
            row["h_nm"],
            marker="*",
            s=130,
            color="white",
            edgecolor="black",
            label="Model optimum",
            zorder=3,
        )
        if "D_TEM_nm" in row:
            ax.scatter(
                row["D_TEM_nm"],
                row["h_TEM_nm"],
                marker="o",
                s=60,
                color="tab:red",
                edgecolor="black",
                label="TEM comparison",
                zorder=3,
            )
        ax.set_xlabel("D (nm)")
        ax.set_ylabel("h (nm)")
        ax.set_title(f"{sample}: h-D energy contour")
        ax.legend()
        fig.tight_layout()
        safe_name = str(sample).lower().replace(" ", "_")
        fig.savefig(out / f"h_D_energy_contour_{safe_name}.png")
        plt.close(fig)


def save_component_plot(summary: pd.DataFrame, out: Path) -> None:
    """Save signed DeltaG components at optimum."""
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    x = summary["x_Al"].to_numpy()
    components = [
        ("E_surface_eV_per_dot", "E_surface"),
        ("signed_E_relax_eV_per_dot", "-E_relax"),
        ("signed_E_mu_eV_per_dot", "-Delta_mu V"),
        ("E_defect_eV_per_dot", "E_defect"),
        ("E_supply_penalty_eV_per_dot", "E_supply_penalty"),
        ("DeltaG_eV_per_dot", "DeltaG"),
    ]
    for column, label in components:
        ax.plot(x, summary[column], marker="o", label=label)
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_xlabel("Al composition x")
    ax.set_ylabel("Energy component (eV/dot)")
    ax.set_title("DeltaG components at optimum")
    ax.legend(ncol=2)
    fig.tight_layout()
    fig.savefig(out / "deltaG_components_vs_Al.png")
    plt.close(fig)


def save_residual_plots(summary: pd.DataFrame, out: Path) -> None:
    """Save TEM-model residual and normalized comparison plots."""
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.8), sharex=True)
    residuals = [
        ("residual_h_TEM_minus_model_nm", "TEM - Model h (nm)"),
        ("residual_D_TEM_minus_model_nm", "TEM - Model D (nm)"),
        ("residual_AR_TEM_minus_model", "TEM - Model AR"),
    ]
    for ax, (column, ylabel) in zip(axes, residuals, strict=True):
        ax.axhline(0.0, color="black", linewidth=0.8)
        ax.bar(summary["x_Al"], summary[column], width=0.055)
        ax.set_xlabel("Al composition x")
        ax.set_ylabel(ylabel)
    fig.suptitle("Residuals: TEM - physics-only model")
    fig.tight_layout()
    fig.savefig(out / "residuals_TEM_minus_model.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.8), sharex=True)
    ratios = [
        ("ratio_h_model_over_TEM", "Model/TEM h"),
        ("ratio_D_model_over_TEM", "Model/TEM D"),
        ("ratio_AR_model_over_TEM", "Model/TEM AR"),
    ]
    for ax, (column, ylabel) in zip(axes, ratios, strict=True):
        ax.axhline(1.0, color="black", linewidth=0.8)
        ax.plot(summary["x_Al"], summary[column], marker="o")
        ax.set_xlabel("Al composition x")
        ax.set_ylabel(ylabel)
    fig.suptitle("Normalized comparison: physics-only model / TEM")
    fig.tight_layout()
    fig.savefig(out / "normalized_model_TEM_comparison.png")
    plt.close(fig)


def plot_loo_outputs(
    predictions: pd.DataFrame,
    fold_summary: pd.DataFrame,
    out: Path,
    physical: PhysicalParams,
) -> None:
    """Save LOO validation figures."""
    setup_plot_style()
    heldout = predictions.loc[predictions["prediction_role"] == "heldout"].copy()
    save_physics_comparison_plot(heldout, out / "loo_predicted_vs_TEM.png")

    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.8))
    residuals = [
        ("heldout_h_error", "Held-out h error (nm)"),
        ("heldout_D_error", "Held-out D error (nm)"),
        ("heldout_AR_error", "Held-out AR error"),
    ]
    for ax, (column, ylabel) in zip(axes, residuals, strict=True):
        ax.axhline(0.0, color="black", linewidth=0.8)
        ax.bar(fold_summary["fold"], fold_summary[column])
        ax.set_ylabel(ylabel)
        ax.tick_params(axis="x", rotation=25)
    fig.suptitle("Leave-one-out held-out residuals")
    fig.tight_layout()
    fig.savefig(out / "loo_fold_residuals.png")
    plt.close(fig)

    acb = predictions.loc[predictions["fold"] == "AC->B"].copy()
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.8), sharex=True)
    comparisons = [
        ("h_nm", "h_TEM_nm", "h (nm)"),
        ("D_nm", "D_TEM_nm", "D (nm)"),
        ("AR", "AR_TEM", "AR"),
    ]
    for ax, (model_col, tem_col, ylabel) in zip(axes, comparisons, strict=True):
        colors = ["tab:red" if role == "heldout" else "tab:blue" for role in acb["prediction_role"]]
        ax.scatter(acb["sample"], acb[model_col], c=colors, s=65, label="AC->B prediction")
        ax.plot(acb["sample"], acb[tem_col], linestyle="--", marker="s", color="black", label="TEM comparison")
        ax.set_ylabel(ylabel)
        ax.tick_params(axis="x", rotation=20)
    axes[0].legend()
    fig.suptitle("A,C -> B prediction without B TEM in the fit")
    fig.tight_layout()
    fig.savefig(out / "loo_A_C_to_B_prediction.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.6, 4.4))
    labels = ["mu0_fit", "mu1_fit", "mu2_fit"]
    x = np.arange(len(fold_summary))
    width = 0.24
    for i, label in enumerate(labels):
        ax.bar(x + (i - 1) * width, fold_summary[label] / 1.0e9, width=width, label=label)
    ax.axhline(physical.mu0 / 1.0e9, color="tab:blue", linestyle=":", linewidth=1.0)
    ax.axhline(physical.mu1 / 1.0e9, color="tab:orange", linestyle=":", linewidth=1.0)
    ax.axhline(physical.mu2 / 1.0e9, color="tab:green", linestyle=":", linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(fold_summary["fold"])
    ax.set_ylabel("Fitted mu coefficient (10^9 J/m^3)")
    ax.set_title("LOO fitted Delta_mu parameters")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "parameter_sensitivity_mu.png")
    plt.close(fig)


def trend_diagnostics(summary: pd.DataFrame) -> dict[str, bool | str]:
    """Return common trend checks."""
    model_h_max = str(summary.loc[summary["h_nm"].idxmax(), "sample"])
    model_D_max = str(summary.loc[summary["D_nm"].idxmax(), "sample"])
    model_AR_max = str(summary.loc[summary["AR"].idxmax(), "sample"])
    tem_h_max = str(summary.loc[summary["h_TEM_nm"].idxmax(), "sample"])
    tem_D_max = str(summary.loc[summary["D_TEM_nm"].idxmax(), "sample"])
    tem_AR_max = str(summary.loc[summary["AR_TEM"].idxmax(), "sample"])
    return {
        "u_el_increases": bool(np.all(np.diff(summary["u_el_GJ_per_m3"]) >= -1.0e-12)),
        "model_h_max": model_h_max,
        "model_D_max": model_D_max,
        "model_AR_max": model_AR_max,
        "tem_h_max": tem_h_max,
        "tem_D_max": tem_D_max,
        "tem_AR_max": tem_AR_max,
        "reproduces_B_largest_h": model_h_max == "Sample B",
        "reproduces_B_largest_D": model_D_max == "Sample B",
        "reproduces_C_largest_AR": model_AR_max == "Sample C",
        "any_boundary": bool(summary["any_boundary_warning"].any()),
    }


def print_summary_table(summary: pd.DataFrame, title: str) -> None:
    """Print compact summary table."""
    cols = [
        "sample",
        "x_Al",
        "h_nm",
        "D_nm",
        "AR",
        "volume_nm3",
        "V_supply_nm3",
        "u_el_GJ_per_m3",
        "delta_mu_J_per_m3",
        "DeltaG_eV_per_dot",
        "boundary_flags",
    ]
    print(f"\n=== {title} ===")
    print(summary[cols].to_string(index=False, float_format=lambda value: f"{value:.5g}"))


def print_physics_diagnostics(summary: pd.DataFrame) -> None:
    """Print physics-only automatic diagnostics."""
    diag = trend_diagnostics(summary)
    print("\n=== Physics-only diagnostics ===")
    print(f"u_el increases with Al composition: {'YES' if diag['u_el_increases'] else 'NO'}")
    print(f"Model h maximum: {diag['model_h_max']} (TEM: {diag['tem_h_max']})")
    print(f"Model D maximum: {diag['model_D_max']} (TEM: {diag['tem_D_max']})")
    print(f"Model AR maximum: {diag['model_AR_max']} (TEM: {diag['tem_AR_max']})")
    print(
        "Sample B largest h,D reproduced: "
        f"{'YES' if diag['reproduces_B_largest_h'] and diag['reproduces_B_largest_D'] else 'NO'}"
    )
    print(
        "Sample C largest AR reproduced: "
        f"{'YES' if diag['reproduces_C_largest_AR'] else 'NO'}"
    )
    print(
        "No boundary optimum: "
        f"{'YES' if not diag['any_boundary'] else 'NO - boundary optimum detected'}"
    )
    if diag["any_boundary"]:
        for _, row in summary.loc[summary["any_boundary_warning"]].iterrows():
            print(f"  {row['sample']}: {row['boundary_flags']}")


def print_loo_diagnostics(fold_summary: pd.DataFrame, predictions: pd.DataFrame) -> None:
    """Print LOO automatic diagnostics."""
    print("\n=== Leave-one-out diagnostics ===")
    heldout = predictions.loc[predictions["prediction_role"] == "heldout"]
    for _, row in fold_summary.iterrows():
        print(
            f"{row['fold']}: heldout={row['heldout_sample']}, "
            f"h_error={row['heldout_h_error']:.3g} nm, "
            f"D_error={row['heldout_D_error']:.3g} nm, "
            f"AR_error={row['heldout_AR_error']:.3g}, "
            f"boundary={row['heldout_boundary_flags']}"
        )
    acb = fold_summary.loc[fold_summary["fold"] == "AC->B"].iloc[0]
    print(
        "A,C -> B predicts B largest h,D without B TEM in fit: "
        f"h={'YES' if acb['predicted_B_largest_h'] else 'NO'}, "
        f"D={'YES' if acb['predicted_B_largest_D'] else 'NO'}"
    )
    print(
        "Held-out mean absolute errors: "
        f"h={heldout['residual_h_TEM_minus_model_nm'].abs().mean():.3g} nm, "
        f"D={heldout['residual_D_TEM_minus_model_nm'].abs().mean():.3g} nm, "
        f"AR={heldout['residual_AR_TEM_minus_model'].abs().mean():.3g}"
    )


def run_compare_mode(config: ModelConfig) -> None:
    """Regenerate comparison plots from physics-only summary, or run physics."""
    summary_path = config.runtime.output_dir / "physics_only_summary.csv"
    scan_path = config.runtime.output_dir / "physics_only_energy_scan.csv"
    if summary_path.exists() and scan_path.exists():
        summary = pd.read_csv(summary_path)
        scan = pd.read_csv(scan_path)
        plot_physics_outputs(summary, scan, config.runtime.output_dir)
        print(f"Comparison plots regenerated under: {config.runtime.output_dir}")
    else:
        print("physics_only CSV files not found; running physics-only first.")
        run_physics_only(config)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="TEM-independent QD shape model and leave-one-out validation.",
    )
    parser.add_argument("--mode", choices=("physics", "loo", "compare"), default="physics")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--y-In", type=float, default=0.20)
    parser.add_argument("--top-ratio", type=float, default=0.30)
    parser.add_argument("--gamma-side", type=float, default=1.5, help="J/m^2")
    parser.add_argument("--gamma-top", type=float, default=1.2, help="J/m^2")
    parser.add_argument("--gamma-interface", type=float, default=0.2, help="J/m^2")
    parser.add_argument("--eta-max", type=float, default=0.7)
    parser.add_argument("--AR0", type=float, default=0.08)
    parser.add_argument("--eps-crit", type=float, default=0.025)
    parser.add_argument("--defect-coeff", type=float, default=5.0e10, help="J/m^3")
    parser.add_argument("--mu0", type=float, default=2.0e8, help="J/m^3")
    parser.add_argument("--mu1", type=float, default=1.0e9, help="J/m^3")
    parser.add_argument("--mu2", type=float, default=3.0e9, help="J/m^3")
    parser.add_argument("--V-supply0-nm3", type=float, default=900.0)
    parser.add_argument("--supply1", type=float, default=20.0)
    parser.add_argument("--supply2", type=float, default=-100.0)
    parser.add_argument("--k-supply-eV", type=float, default=5_000.0)
    parser.add_argument("--h-min-nm", type=float, default=1.5)
    parser.add_argument("--h-max-nm", type=float, default=6.0)
    parser.add_argument("--D-min-nm", type=float, default=15.0)
    parser.add_argument("--D-max-nm", type=float, default=50.0)
    parser.add_argument("--AR-min", type=float, default=0.05)
    parser.add_argument("--AR-max", type=float, default=0.18)
    parser.add_argument("--n-h-grid", type=int, default=151)
    parser.add_argument("--n-D-grid", type=int, default=176)
    parser.add_argument("--lambda-mu", type=float, default=0.1)
    parser.add_argument("--mu-scale", type=float, default=1.0e9, help="J/m^3")
    parser.add_argument("--mu-fit-span", type=float, default=3.0e9, help="J/m^3")
    parser.add_argument("--de-maxiter", type=int, default=24)
    parser.add_argument("--de-popsize", type=int, default=8)
    parser.add_argument("--de-seed", type=int, default=7)
    return parser.parse_args()


def config_from_args(args: argparse.Namespace) -> ModelConfig:
    """Build validated config from CLI arguments."""
    if args.output_dir is None:
        output_dir = Path("outputs/physics_only" if args.mode in {"physics", "compare"} else "outputs/leave_one_out")
    else:
        output_dir = args.output_dir
    if args.h_min_nm <= 0.0 or args.h_max_nm <= args.h_min_nm:
        raise ValueError("Require 0 < h-min-nm < h-max-nm.")
    if args.D_min_nm <= 0.0 or args.D_max_nm <= args.D_min_nm:
        raise ValueError("Require 0 < D-min-nm < D-max-nm.")
    if args.AR_min <= 0.0 or args.AR_max <= args.AR_min:
        raise ValueError("Require 0 < AR-min < AR-max.")
    if args.n_h_grid < 3 or args.n_D_grid < 3:
        raise ValueError("n-h-grid and n-D-grid must be at least 3.")
    if args.k_supply_eV < 0.0:
        raise ValueError("--k-supply-eV must be non-negative.")
    if args.mu_scale <= 0.0 or args.mu_fit_span <= 0.0:
        raise ValueError("--mu-scale and --mu-fit-span must be positive.")

    physical = PhysicalParams(
        y_In=args.y_In,
        top_ratio=args.top_ratio,
        gamma_side=args.gamma_side,
        gamma_top=args.gamma_top,
        gamma_interface=args.gamma_interface,
        eta_max=args.eta_max,
        AR0=args.AR0,
        eps_crit=args.eps_crit,
        defect_coeff=args.defect_coeff,
        mu0=args.mu0,
        mu1=args.mu1,
        mu2=args.mu2,
    )
    growth = GrowthParams(
        V_supply0_nm3=args.V_supply0_nm3,
        supply1=args.supply1,
        supply2=args.supply2,
        k_supply_eV=args.k_supply_eV,
    )
    bounds = OptimizationBounds(
        h_min_nm=args.h_min_nm,
        h_max_nm=args.h_max_nm,
        D_min_nm=args.D_min_nm,
        D_max_nm=args.D_max_nm,
        AR_min=args.AR_min,
        AR_max=args.AR_max,
        n_h_grid=args.n_h_grid,
        n_D_grid=args.n_D_grid,
    )
    runtime = RuntimeConfig(
        mode=args.mode,
        output_dir=output_dir,
        lambda_mu=args.lambda_mu,
        mu_scale=args.mu_scale,
        mu_fit_span=args.mu_fit_span,
        de_maxiter=args.de_maxiter,
        de_popsize=args.de_popsize,
        de_seed=args.de_seed,
    )
    return ModelConfig(physical=physical, growth=growth, bounds=bounds, runtime=runtime)


def main() -> None:
    """Run the selected calculation mode."""
    config = config_from_args(parse_args())
    if config.runtime.mode == "physics":
        run_physics_only(config)
    elif config.runtime.mode == "loo":
        run_leave_one_out(config)
    elif config.runtime.mode == "compare":
        run_compare_mode(config)
    else:
        raise ValueError(f"Unsupported mode: {config.runtime.mode}")
    print(f"\nOutputs saved under: {config.runtime.output_dir}")


if __name__ == "__main__":
    main()
