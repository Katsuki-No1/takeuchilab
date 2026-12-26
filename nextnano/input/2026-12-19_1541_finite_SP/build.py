"""Prepare inputs only. No subprocess, solver or fitting step."""
import argparse
import csv
import importlib.util
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent / "2026-12-18_1541_Al_loss"
BASE = HERE.parent / "2026-12-03_InGaN_QD_preliminary"
REF = HERE.parent / "2026-11-03_III-N_material_params"
KEYS = {"GaN": "GaN", "WL_In10": "WL_In20", "QD_In40": "QD_In25",
        "Barrier_Al10": "Barrier_Al10", "Barrier_Al20": "Barrier_Al20"}
# The parent grid spans +/-23 nm. A smaller lateral box breaks WL periodicity.
BOX = {"x": [-23.0, 23.0], "y": [-23.0, 23.0], "z": [0.5, 35.8]}
STACK_TOP_NM = 36.3156276671
CURRENTS = """currents {
    electron_mobility { low_field_model = constant }
    hole_mobility { low_field_model = constant }
    recombination_model { SRH = yes Auger = no radiative = yes enable_generation = yes }
    output_fermi_levels {} output_recombination {} output_currents {}
}
"""


def validate(c):
    template = json.loads((HERE / "conditions.template.json").read_text())
    if set(c) != set(template) or c["mode"] not in ("dark", "cw"):
        raise ValueError("use conditions.template.json and mode dark or cw")
    if not isinstance(c["condition_source"], str) or not c["condition_source"].strip():
        raise ValueError("document condition_source and assumptions")

    def check(values, name, allow_zero=False):
        v = values[name]
        if type(v) not in (float, int) or not math.isfinite(v) or v < 0 or (not v and not allow_zero):
            raise ValueError(f"missing or invalid {name}")
        if name.endswith("_states") and type(v) is not int:
            raise ValueError(f"{name} must be an integer")

    for key in set(template) - {"mode", "condition_source", "cw"}:
        check(c, key, key in ("cap_nm", "donor_energy_eV"))
    if c["mode"] == "cw":
        if set(c["cw"]) != set(KEYS):
            raise ValueError("specify each CW material")
        for name, values in c["cw"].items():
            if set(values) != set(template["cw"][name]):
                raise ValueError(f"incomplete transport data for {name}")
            for key in values:
                check(values, key, key == "generation_cm3_s")
        if not any(c["cw"][k]["generation_cm3_s"] for k in ("GaN", "WL_In10", "QD_In40")):
            raise ValueError("CW requires generation even in the Al00 control")


def materials(c, parent):
    spec = importlib.util.spec_from_file_location("material_recipe", BASE / "prepare.py")
    recipe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(recipe)
    recipe.TEMP_K, recipe.WL_X, recipe.QD_X = c["temperature_K"], 0.10, 0.40
    if recipe.digest(REF / "params.csv") != parent["params_sha256"]:
        raise ValueError("material reference changed, review selected records")
    with (REF / "params.csv").open(encoding="utf-8-sig") as f:
        rows = {r["record_id"]: r for r in csv.DictReader(f)}
    ids = set()
    data = recipe.make_materials(rows, ids)
    if sorted(ids) != parent["record_ids"] or len(ids) != 110:
        raise ValueError("changed material selection")
    raw = {name: recipe.derive(data[key]) for name, key in KEYS.items()}
    blocks = {}
    for name, values in raw.items():
        for k in ("e31", "e33", "e15", "Psp"):
            if values[k] != parent["unscaled"][name][k]:
                raise ValueError(f"unexpected polarization for {name}/{k}")
        text = recipe.material_block(name, values)
        if c["mode"] == "cw":
            a = c["cw"][name]
            # Explicit mobilities at this T. No inherited temperature power law.
            text = text.replace("mumax = 100 exponent = 1", f"mumax = {a['mu_n_cm2_Vs']} exponent = 0", 1)
            text = text.replace("mumax = 100 exponent = 1", f"mumax = {a['mu_p_cm2_Vs']} exponent = 0", 1)
            text = (text[:text.index("            SRH {")]
                    + f"            SRH {{ tau_n = {a['tau_n_s']} nref_n = {a['nref_n_cm3']} "
                    + f"tau_p = {a['tau_p_s']} nref_p = {a['nref_p_cm3']} }}\n"
                    + "            Auger { c_n = 0 c_p = 0 }\n"  # required DB entry, disabled
                    + f"            radiative {{ c = {a['B_cm3_s']} }}\n        }}\n"
                    + text[text.index("        kp_6_bands {"):])
        blocks[name] = text
    return recipe.digest, raw, blocks


def device(c, template, barrier):
    cw = c["mode"] == "cw"
    # The checked parent supplies only the active geometry, crystal axes and mesh.
    body = template.split("database {")[0].split("\n", 1)[1].replace("Barrier_Al10", barrier)
    body = body.replace("temperature = 300.0", f"temperature = {c['temperature_K']}")
    body = body.replace("z = yes", "z = no")
    run = ("current_poisson {} quantum_current_poisson { output_log = yes }"
           if cw else "poisson {} quantum_poisson { output_log = yes }")
    body = body.replace("poisson {} quantum {}", run)
    body = body.replace("contacts { fermi { name = fermi bias = 0 } }",
                        "contacts { ohmic { name = back bias = 0 } }\n"
                        "impurities { donor { name = ND "
                        f"energy = {c['donor_energy_eV']} degeneracy = {c['donor_degeneracy']} }} }}")
    body = body.replace(" contact { name = fermi }", "")
    slab = f"    region {{ cuboid {{ x = {BOX['x']} y = {BOX['y']} z = "
    top = STACK_TOP_NM + c["cap_nm"]
    if cw:
        body = body.replace("structure {", CURRENTS + "structure {\n    output_generation {}")

        def generation(name):
            rate = c["cw"][name]["generation_cm3_s"]
            return f" generation {{ constant {{ add = no rate = {rate} }} }}"

        # Only the active stack and cap are pumped. Leave the undoped buffer,
        # n-GaN and ohmic contact dark, without imposing a carrier reflecting wall.
        background = '    region { everywhere {} binary { name = "GaN" } }'
        before, after = body.split(background)
        illuminated = slab + f"[0.0,{top}] }}" + generation("GaN") + " }"
        for name in KEYS:
            if name == "GaN":  # Al00 spacers already have the GaN source.
                continue
            token = f'binary {{ name = "{name}" }}'
            after = after.replace(token, token + generation(name))
        body = before + background + "\n" + illuminated + after
    interface = -c["buffer_nm"]
    bottom = interface - c["n_GaN_nm"]
    contact = bottom + min(0.5, c["n_GaN_nm"]/4)
    lower = (slab + f"[{bottom},{interface}] }} doping {{ constant {{ name = ND "
             + f"conc = {c['donors_cm3']} }} }} }}\n"
             + slab + f"[{bottom},{contact}] }} contact {{ name = back }} }}\n")
    body = body.replace("}\ngrid {", lower + "}\ngrid {")
    body = body.replace("        line { pos = -8.0000000000 spacing = 0.9 }",
                        "\n".join(f"        line {{ pos = {z} spacing = {step} }}"
                                  for z, step in [(bottom, .25), (contact, .25), (interface, .9)]))
    cap = c["cap_nm"]
    body = body.replace("        line { pos = 40.4456276671 spacing = 0.9 }",
                        f"        line {{ pos = {top} spacing = 0.9 }}" if cap else "")
    body = body.replace("output_carrier_densities {}", "output_carrier_densities {} output_ionized_dopant_densities {}")
    body = body.replace("output_potential {}", "output_potential {} output_electric_field {}")
    old_box = "x = [-20.5,20.5] y = [-20.5,20.5] z = [11.8851434809,24.1902869618]"
    if body.count(old_box) != 1:
        raise ValueError("review parent quantum boundaries")
    coordinates = " ".join(f"{axis} = {BOX[axis]}" for axis in "xyz")
    body = body.replace(old_box, coordinates + "\n        no_density = no\n        output_quantum_densities {}")
    for band, n in (("Gamma", c["electron_states"]), ("kp_6band", c["hole_states"])):
        body = body.replace(band + " { num_ev = 2 }", band + f" {{ num_ev = {n} }}")
    return body.replace("max_num = 2", f"max_num = {max(c['electron_states'], c['hole_states'])}")


def build(c, target):
    validate(c)
    parent = json.loads((PARENT / "variants.json").read_text())
    digest, raw, blocks = materials(c, parent)
    source = PARENT / "Al10.nnp"
    if digest(source) != parent["cases"]["Al10"]["sha256"]:
        raise ValueError("parent geometry input changed")
    manifest = {k: parent[k] for k in ("sample_id", "params_sha256", "record_ids",
                                       "density", "TEM_path", "TEM_sha256", "conversion_rules")}
    manifest.update(conditions=c, parent_sha256=digest(source), recipe_sha256=digest(BASE / "prepare.py"),
                    builder_sha256=digest(Path(__file__)), cases={})
    manifest["conversion_rules"].update(
        layer_geometry="Finite z. Three aligned dots, four barriers, xy periodic. Back ohmic, top uncontacted.",
        conditions="Full polarization, Varshni at specified T, fixed lattice. See conditions.",
        supplemental_db_values="GaN proxy optical epsilon 5.29, density 5316 kg/m3, classical "
        "HH/LH/SO masses as in input. Check classical densities. CW uses specified mobilities at T "
        "and SRH plus radiative, no Auger. Dark and bulk transport placeholders inactive.")
    target.mkdir(exist_ok=False)
    for original, name in [(REF / "params.csv", "params_snapshot.csv"),
                           (REF / "README.md", "material_reference.md")]:
        (target / name).write_bytes(original.read_bytes())
    launcher = (PARENT / "run.ps1").read_text().replace(
        "foreach($name in", "New-Item -ItemType Directory -Force -Path $dest | Out-Null\nforeach($name in")
    (target / "run.ps1").write_text(launcher)

    def write(name, prefix, names):
        file = target / (name + ".nnp")
        file.write_text(prefix + "database {\n" + "".join(blocks[k] for k in names) + "}\n")
        return digest(file)

    for al in ("Al00", "Al10", "Al20"):
        barrier = "GaN" if al == "Al00" else "Barrier_" + al
        names = list(dict.fromkeys(["GaN", "WL_In10", "QD_In40", barrier]))
        geom = parent["cases"][al]["geometry"]
        del geom["central_quantum_box_nm"]
        geom["quantum_box_nm"] = BOX
        if BOX["x"] != [-geom["xy_half_nm"], geom["xy_half_nm"]] or BOX["y"] != BOX["x"]:
            raise ValueError("WL quantum region must span the full lateral period")
        geom["generation_z_nm"] = [0., STACK_TOP_NM + c["cap_nm"]] if c["mode"] == "cw" else None
        manifest["cases"][al] = dict(
            sha256=write(al, device(c, source.read_text(), barrier), names),
            geometry=geom, insertion_material=barrier, source_fraction=1.,
            materials={k: raw[k] for k in names})
    bulk = (BASE / "material_check.nnp").read_text().split("database {")[0]
    bulk = bulk.replace("temperature = 15.0", f"temperature = {c['temperature_K']}")
    bulk = bulk.replace("WL_In20", "WL_In10").replace("QD_In25", "QD_In40")
    manifest["bulk"] = dict(sha256=write("bulk", bulk, KEYS), order=list(KEYS))
    (target / "variants.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")


def verify_bulk(target):
    """Check previously produced files only, before any device run."""
    import hashlib
    import numpy as np

    manifest = json.loads((target / "variants.json").read_text())
    out = HERE.parents[1] / "output" / target.name
    if hashlib.sha256((out / "bulk/bulk.nnp").read_bytes()).hexdigest() != manifest["bulk"]["sha256"]:
        raise ValueError("bulk input mismatch")
    table = np.loadtxt(out / "bulk/bias_00000/bandedges.dat", skiprows=1)
    materials_used = {k: v for case in manifest["cases"].values() for k, v in case["materials"].items()}
    checks = {}
    for i, name in enumerate(manifest["bulk"]["order"]):
        x = table[(table[:, 0] > 8*i+.5) & (table[:, 0] < 8*(i+1)-.5)]
        if not len(x):
            raise ValueError(f"no points for {name}")
        vb = x[:, 2:5].max(axis=1)
        np.testing.assert_allclose(vb, materials_used[name]["Evmax"], atol=1e-7, rtol=0)
        np.testing.assert_allclose(x[:, 1]-vb, materials_used[name]["gap_at_T"], atol=1e-7, rtol=0)
        checks[name] = [vb[0], x[0, 1]-vb[0]]
    with (out / "bulk_verified.json").open("x") as f:
        json.dump(checks, f, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id", help="new directory name under nextnano/input")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--conditions", type=Path)
    action.add_argument("--verify-bulk", action="store_true")
    args = parser.parse_args()
    if not args.run_id or Path(args.run_id).name != args.run_id or args.run_id == "..":
        parser.error("run_id must be a single directory name")
    directory = HERE.parent / args.run_id
    if args.verify_bulk:
        verify_bulk(directory)
    else:
        build(json.loads(args.conditions.read_text()), directory)
