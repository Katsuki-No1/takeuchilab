from __future__ import annotations

import copy
import csv
import json
from pathlib import Path
import re
import shutil
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent / "2026-12-03_InGaN_QD_preliminary"
sys.path.insert(0, str(PARENT))
import prepare as parent

MATERIAL = HERE.parent / parent.DB_PATH
SPEC = json.loads((PARENT / "parameters.json").read_text(encoding="utf-8"))
DISPERSION = """dispersion {
    path {
        name = "inplane"
        point { k = [0,0,0] }
        point { k = [0,0.5,0] }
        num_points = 11
    }
    output_dispersions { max_num = 30 }
}"""


def emit(name, sample, temperature=15, width=1.9, fraction=.20, al=None, step=.13, margin=None):
    g = copy.deepcopy(SPEC["geometry"][sample])
    nominal_al = g["AlGaN_x"]
    g.update(WL_nm=width, WL_x=fraction, AlGaN_x=nominal_al if al is None else al)
    g["GaN_nm"] = g["pitch_nm"] - g["AlGaN_nm"] - width
    parent.TEMP_K = temperature
    parent.WL_X = fraction
    used = set()
    raw = parent.make_materials(rows, used)
    materials = {key: parent.derive(value) for key, value in raw.items()}
    if g["AlGaN_nm"] and g["AlGaN_x"] == 0:
        materials["Barrier_Al0"] = materials["GaN"]
    source = parent.make_input(materials, g, "WL")
    source = re.sub(r"spacing = ([\d.]+)", f"spacing = {step}", source)
    if margin is not None:
        lo = g["pitch_nm"] + g["AlGaN_nm"]
        hi = lo + width
        source = re.sub(r'(name = "active"\s+x = )\[[^\]]+\]',
                        rf"\g<1>[{lo-margin:.10g},{hi+margin:.10g}]", source)
    source = source.replace("Gamma { num_ev = 6 }", f"Gamma {{ num_ev = 30 {DISPERSION} }}")
    source = source.replace("kp_6band { num_ev = 8 }", f"kp_6band {{ num_ev = 30 {DISPERSION} }}")
    source = source.replace("max_num = 8", "max_num = 30")
    # The legacy material label is replaced when using a different composition.
    source = source.replace("WL_In20", f"WL_In{round(fraction*100)}")
    (HERE / f"{name}.nnp").write_text(source, encoding="utf-8")
    active = ["GaN", "WL_In20"]
    if g["AlGaN_nm"]:
        active.append(f"Barrier_Al{int(100*g['AlGaN_x'])}")
    cases[name] = dict(sample=sample, temperature_K=temperature, geometry=g, grid_nm=step,
                       quantum_margin_nm=margin, input_sha256=parent.digest(HERE / f"{name}.nnp"),
                       actual_material_values={key.replace("WL_In20", f"WL_In{round(fraction*100)}"): materials[key] for key in active},
                       record_ids=sorted(record_id for record_id in used
                                         if g["AlGaN_nm"] and g["AlGaN_x"] or
                                         not (record_id.startswith("AlN_") or record_id.startswith("AlGaN_"))))


def emit_qd():
    name = "1541_QD_48"
    old = HERE.parent / "2026-12-03_InGaN_QD_escape_optics" / "1541_valence24.nnp"
    source = old.read_text(encoding="utf-8").replace("num_ev = 24", "num_ev = 48").replace("max_num = 24", "max_num = 48")
    (HERE / f"{name}.nnp").write_text(source, encoding="utf-8")
    cases[name] = dict(sample="1541", temperature_K=15, geometry=SPEC["geometry"]["1541"],
                       parent_input=str(old.relative_to(HERE.parents[2])), input_sha256=parent.digest(HERE / f"{name}.nnp"),
                       record_ids=[v for v in SPEC["params_record_ids"]],
                       actual_material_values={k:v for k,v in SPEC["materials"].items() if k!="Barrier_Al20"})


if __name__ == "__main__":
    if parent.digest(MATERIAL) != SPEC["params_sha256"]:
        raise ValueError("The validated parameter set has changed")
    shutil.copyfile(MATERIAL, HERE / "params_snapshot.csv")
    with MATERIAL.open(encoding="utf-8-sig") as stream:
        rows = {row["record_id"]: row for row in csv.DictReader(stream)}
    cases = {}
    emit("1541_base", "1541")
    emit("1541_fine", "1541", step=.08)
    emit("1541_wide_basis", "1541", margin=4.0)
    for tag, changes in (
        ("thin", {"width":1.6}), ("thick", {"width":2.2}),
        ("in15", {"fraction":.15}), ("in25", {"fraction":.25}),
        ("al0", {"al":0.0}), ("al20", {"al":.20}),
        ("150K", {"temperature":150}), ("300K", {"temperature":300}),
    ):
        emit(f"1541_{tag}", "1541", **changes)
    for sample in ("1537", "1542"):
        for temperature in (15, 150, 300):
            emit(f"{sample}_{temperature}K", sample, temperature=temperature)
    emit_qd()
    (HERE / "parameters.json").write_text(json.dumps({
        "params_sha256": parent.digest(MATERIAL), "parent_case": PARENT.name,
        "parent_conversion_rules": SPEC["methods"],
        "changes": ["Planar WL meshed separately from 3D QD. WL thickness changes hold pitch and Al thickness constant.",
                    "WL 1.6/2.2 nm and In 15/25% are sensitivity cases, not measured bounds.",
                    "Al 0% uses GaN for the layer of unchanged thickness.",
                    "Optical momenta use an explicit supplemental set from Rinke et al. Table V in postprocessing."],
        "cases":cases}, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")

