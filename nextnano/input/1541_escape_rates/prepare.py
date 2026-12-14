"""Prepare fixed-geometry Al controls without launching nextnano."""

import argparse
import csv
import hashlib
import json
import math
import re
from pathlib import Path
from runpy import run_path

HERE = Path(__file__).resolve().parent
INPUT = HERE.parent
BASE = INPUT / "2026-12-06_1541_WL_less_than_QD"
BASE_CASE = "1541_wl15_qd18p85_25K"
MATERIAL_REFERENCE = INPUT / "2026-11-03_III-N_material_params"


def prepare(temperatures, grid_factor, quantum_padding_nm):
    if (not all(math.isfinite(t) and t > 0 for t in temperatures)
            or not 0 < grid_factor <= 1
            or not 0 <= quantum_padding_nm <= 4):
        raise ValueError("use positive temperatures, 0 < grid factor ≤ 1, and 0–4 nm padding")
    reference_bytes = (MATERIAL_REFERENCE / "README.md").read_bytes()
    csv_path = MATERIAL_REFERENCE / "params.csv"
    spec = json.loads((BASE / "variants.json").read_text(encoding="utf-8"))
    baseline = spec["cases"][BASE_CASE]
    source = BASE / f"{BASE_CASE}.nnp"
    model = run_path(str(INPUT / "2026-12-03_InGaN_QD_preliminary/prepare.py"))
    digest = model["digest"]
    if digest(csv_path) != spec["params_sha256"] or digest(source) != baseline["sha256"]:
        raise ValueError("material reference or adopted input changed; reconcile records before use")
    with csv_path.open(encoding="utf-8-sig") as stream:
        rows = {row["record_id"]: row for row in csv.DictReader(stream)}
    globals_ = model["make_materials"].__globals__
    globals_.update(WL_X=.15, QD_X=.1885, TEMP_K=25.)
    used = set()
    alloys = model["make_materials"](rows, used)
    if sorted(used) != baseline["record_ids"]:
        raise ValueError("material generator selected different reference records")
    derive, block, num = (model[key] for key in ("derive", "material_block", "number"))
    names = {"GaN": "GaN", "WL_In15": "WL_In20", "QD_In18p85": "QD_In25",
             "Barrier_Al10": "Barrier_Al10"}
    for name, key in names.items():
        if derive(alloys[key]) != baseline["materials"][name]:
            raise ValueError(f"{name} fails to reproduce the adopted values")
    original = source.read_text(encoding="utf-8")
    previous_block = block("Barrier_Al10", baseline["materials"]["Barrier_Al10"])
    if original.count(previous_block) != 1:
        raise ValueError("cannot locate the unique barrier material block")
    cases = {}
    for temperature in sorted(set(temperatures)):
        globals_["TEMP_K"] = temperature
        for al in (0, 10, 20):
            materials = {name: derive(alloys[key]) for name, key in names.items()
                         if name != "Barrier_Al10"}
            contents = original
            if al:
                barrier_name = f"Barrier_Al{al}"
                materials[barrier_name] = derive(alloys[barrier_name])
                contents = contents.replace(previous_block, block(barrier_name, materials[barrier_name]))
            else:
                barrier_name = "GaN"
                contents = contents.replace(previous_block, "")
            contents = contents.replace('"Barrier_Al10"', f'"{barrier_name}"')
            contents, count = re.subn(r"(?m)^    temperature = [0-9.]+$",
                                      lambda match: match[0] if temperature == 25 else
                                      f"    temperature = {num(temperature)}", contents)
            if count != 1:
                raise ValueError("cannot locate the global temperature")
            if grid_factor != 1:
                contents = re.sub(r"spacing = ([0-9.]+)",
                                  lambda m: f"spacing = {num(float(m[1])*grid_factor)}",
                                  contents)
            geometry = {**baseline["geometry"], "AlGaN_x": al/100}
            if quantum_padding_nm:
                # Change only the local quantum box, not strain/Poisson boundaries.
                before, after = contents.split('        name = "active"\n', 1)
                quantum = {}
                for axis, (lo, hi) in geometry["central_quantum_box_nm"].items():
                    quantum[axis] = [lo-quantum_padding_nm, hi+quantum_padding_nm]
                    if axis in ("x", "y") and max(map(abs, quantum[axis])) >= 18.843:
                        raise ValueError("padding must keep the local quantum box inside the cell")
                    after, count = re.subn(rf"\b{axis} = \[[^\]\n]+\]",
                                           f"{axis} = [{num(quantum[axis][0])},"
                                           f"{num(quantum[axis][1])}]", after, count=1)
                    if count != 1:
                        raise ValueError(f"cannot locate quantum {axis} box")
                contents = before + '        name = "active"\n' + after
                geometry["central_quantum_box_nm"] = quantum
            label = num(temperature).replace(".", "p")
            case_name = f"1541_Al{al:02d}_{label}K"
            encoded = contents.encode("utf-8")
            cases[case_name] = (encoded, {
                "temperature_K": temperature, "al_fraction": al/100, "geometry": geometry,
                "materials": materials, "record_ids": sorted(used),
                "sha256": hashlib.sha256(encoded).hexdigest(),
            })
    record = {
        "sample_id": "1541", "reference_input": str(source.relative_to(INPUT)),
        "reference_sha256": baseline["sha256"], "params_sha256": digest(csv_path),
        "conversion_rules": spec["parent_conversion_rules"],
        "grid_factor": grid_factor, "quantum_padding_nm": quantum_padding_nm,
        "changes": [
            "Replace only the fixed insertion material with GaN/Al10/Al20; vary temperature.",
            "Geometry, adopted In fractions and periodic fields follow the 1541 reference.",
            "If requested, refine the mesh or widen only the local quantum box.",
        ],
        "cases": {name: case for name, (_, case) in cases.items()},
    }
    return record, cases, csv_path.read_bytes(), reference_bytes


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run-id", required=True)
    cli.add_argument("--temperature", type=float, nargs="+", required=True)
    cli.add_argument("--grid-factor", type=float, default=1.)
    cli.add_argument("--quantum-padding-nm", type=float, default=0.)
    args = cli.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.run_id):
        cli.error("run-id must be one directory name")
    target = INPUT / args.run_id
    try:
        if target.exists() or (INPUT.parent / "output" / args.run_id).exists():
            raise ValueError("use a fresh run-id")
        record, cases, csv_bytes, reference_bytes = prepare(
            args.temperature, args.grid_factor, args.quantum_padding_nm)
        target.mkdir()
        for name, (contents, _) in cases.items():
            (target / f"{name}.nnp").write_bytes(contents)
        (target / "params_snapshot.csv").write_bytes(csv_bytes)
        (target / "material_reference.md").write_bytes(reference_bytes)
        (target / "variants.json").write_text(
            json.dumps(record, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
        print(f"Prepared {len(cases)} inputs at {target}")
    except (KeyError, OSError, ValueError) as error:
        cli.error(str(error))


if __name__ == "__main__":
    main()
