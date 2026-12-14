from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np

OUT = Path(__file__).resolve().parent
REPO = OUT.parents[2]
ALLOY = {"1537": 0.0, "1541": 0.1, "1542": 0.2}
TEMP_K = 15.0
WL_X = 0.20
QD_X = 0.25
VM_FIELDS = ("lattice_a", "lattice_c", "me_parallel", "me_perpendicular", "Delta_cr",
             "Delta_so", *(f"A{i}" for i in range(1,7)), *(f"D{i}" for i in range(1,7)),
             "a1_interband", "a2_interband", "C11", "C12", "C13", "C33", "C44",
             "d31", "d33", "d15", "Psp")
DB_PATH = "2026-11-03_III-N_material_params/params.csv"


def number(value):
    return f"{value:.10g}"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def field_record(rows, record_id, used):
    row = rows[record_id]
    if row["usage_status"] not in ("baseline_reference", "requires_conversion",
                                  "baseline_requires_energy_reference_mapping"):
        raise ValueError(f"Invalid material record: {record_id}")
    used.add(record_id)
    return float(row["value"])


def binary_values(rows, binary, used):
    def get(field, source):
        return field_record(rows, f"{binary}_{field}_{source}", used)
    fields = {key:get(key, "VM2007") for key in VM_FIELDS}
    for key in ("Eg_0K","varshni_alpha","varshni_beta"):
        fields[key] = get(key, "Wu2003" if binary == "InN" else "VM2007")
    fields["Evmax"] = get("Evmax_relative_GaN","WeiZunger1996")
    for axis in ("parallel", "perpendicular"):
        fields[f"epsilon_{axis}"] = (get(f"epsilon_static_{axis}_to_c","Fonoberov2003")
                                      if binary != "InN" else
                                      get("epsilon_static_isotropic","Winkelnkemper2006"))
    return fields


def make_materials(rows, used):
    g,a,i = (binary_values(rows,b,used) for b in ("GaN","AlN","InN"))
    def mix(other, x, prefix):
        p = {field:(1-x)*g[field]+x*other[field] for field in g}
        for field, bow in (("Eg_0K","Eg"),("Psp","Psp"),
                           ("varshni_alpha","alpha"),("varshni_beta","beta")):
            if prefix == "InGaN" and bow in ("alpha","beta"):
                continue
            p[field] -= x*(1-x)*field_record(rows, f"{prefix}_bowing_{bow}_VM2007",used)
        return p
    return {"GaN":g,"WL_In20":mix(i,WL_X,"InGaN"),"QD_In25":mix(i,QD_X,"InGaN"),
            "Barrier_Al10":mix(a,0.10,"AlGaN"),"Barrier_Al20":mix(a,0.20,"AlGaN")}


def derive(p):
    d1,d2 = p["Delta_cr"],p["Delta_so"]/3
    centre = (d1-d2)/2
    top = max(d1+d2, centre+np.sqrt(centre**2+2*d2**2))
    return {**p, "delta":[d1,d2,d2], "bandoffset":p["Evmax"]-top,
            "gap_at_T":p["Eg_0K"]-p["varshni_alpha"]*1e-3*TEMP_K**2/(TEMP_K+p["varshni_beta"]),
            "ac_l":p["a1_interband"]+p["D1"],"ac_t":p["a2_interband"]+p["D2"],
            "e31":1e-3*(p["d31"]*(p["C11"]+p["C12"])+p["d33"]*p["C13"]),
            "e33":1e-3*(2*p["d31"]*p["C13"]+p["d33"]*p["C33"]),
            "e15":1e-3*p["d15"]*p["C44"]}


def material_block(name, p, one_band=False):
    list_d = ", ".join(number(p[f"D{i}"]) for i in range(1,7))
    list_delta = ", ".join(number(x) for x in p["delta"])
    lines_A = " ".join(f"A{i} = {number(p[f'A{i}'])}" for i in range(1,7))
    hh_l = -1/(p["A1"]+p["A3"]) if one_band else 1.1
    hh_t = -1/(p["A2"]+p["A4"]) if one_band else 1.6
    return f"""    binary_wz {{
        name = "{name}"
        valence = III_V
        mass_density {{ rho = 5316 }}
        mobility_constant {{
            electrons {{ mumax = 100 exponent = 1 }}
            holes {{ mumax = 100 exponent = 1 }}
        }}
        lattice_consts {{ a = {number(p['lattice_a'])} c = {number(p['lattice_c'])} a_expansion = 0 c_expansion = 0 }}
        dielectric_consts {{ static_a = {number(p['epsilon_perpendicular'])} static_c = {number(p['epsilon_parallel'])} optical_a = 5.29 optical_c = 5.29 }}
        elastic_consts {{ c11 = {number(p['C11'])} c12 = {number(p['C12'])} c13 = {number(p['C13'])} c33 = {number(p['C33'])} c44 = {number(p['C44'])} }}
        piezoelectric_consts {{ e31 = {number(p['e31'])} e33 = {number(p['e33'])} e15 = {number(p['e15'])} }}
        pyroelectric_consts {{ p1 = {number(p['Psp'])} }}
        valence_bands {{
            bandoffset = {number(p['bandoffset'])}
            HH {{ mass_l = {number(hh_l)} mass_t = {number(hh_t)} }}
            LH {{ mass_l = 1.1 mass_t = 0.15 }}
            SO {{ mass_l = 0.15 mass_t = 1.1 }}
            delta = [{list_delta}]
            defpotentials = [{list_d}]
        }}
        conduction_bands {{
            Gamma {{
                bandgap = {number(p['Eg_0K'])}
                bandgap_alpha = {number(p['varshni_alpha']*1e-3)}
                bandgap_beta = {number(p['varshni_beta'])}
                mass_l = {number(p['me_parallel'])}
                mass_t = {number(p['me_perpendicular'])}
                defpot_absolute_l = {number(p['ac_l'])}
                defpot_absolute_t = {number(p['ac_t'])}
            }}
        }}
        recombination {{
            SRH {{ tau_n = 1e-9 nref_n = 1e19 tau_p = 1e-9 nref_p = 1e18 }}
            Auger {{ c_n = 1e-30 c_p = 1e-30 }}
            radiative {{ c = 2e-10 }}
        }}
        kp_6_bands {{ {lines_A} }}
    }}
"""


def geometry():
    data = REPO/"TEM_QD/output/1537_comparison/1537_1541_1542_測定データ.csv"
    with data.open(encoding="utf-8-sig") as f:
        tem = list(csv.DictReader(f))
    eds = REPO/"TEM_QD/output/2026-12-03_AlGaN_EDS_width/measurement.json"
    al = {s["settings"]["sample"]:s["summary"] for s in json.loads(eds.read_text())["samples"]}
    in_eds = REPO/"TEM_QD/output/2026-12-03_In_EDS_WL_proxy/measurement.json"
    wl = json.loads(in_eds.read_text())["provisional_wl_proxy_nm"]
    result = {}
    for sample, portion in ALLOY.items():
        rows = [r for r in tem if r["サンプル"]==sample]
        points = np.array([[float(r["直径 D (nm)"]),float(r["高さ h (nm)"])] for r in rows])
        q1,med,q3 = np.quantile(points,[.25,.5,.75],axis=0)
        chosen = int(np.argmin(np.sum(((points-med)/(q3-q1))**2,axis=1)))
        d,h = (float(x) for x in points[chosen])
        t_al = al[sample]["full_strip_mean_fwhm_nm"] if portion else 0
        pitch = float(np.median(al[sample]["interband_center_spacing_nm"])) if portion else 12+wl
        t_ga = pitch-t_al-wl
        if h > t_ga:
            raise ValueError(f"QD height {h} > GaN cap {t_ga} for {sample}")
        result[sample] = {"D_nm":d,"h_nm":h,"chosen_TEM_row":rows[chosen], "tem_count":len(rows),
                          "tem_median_D_h_nm":med.tolist(),"tem_iqr_D_h_nm":(q3-q1).tolist(),
                          "AlGaN_x":portion,"AlGaN_nm":t_al,"GaN_nm":t_ga,"pitch_nm":pitch,
                          "WL_nm":wl,"WL_x":WL_X,"QD_x":QD_X,
                          "lateral_period_nm":d+16,
                          "TEM_table":str(data.relative_to(REPO)),
                          "TEM_table_sha256":digest(data),
                          "Al_EDS_table":str(eds.relative_to(REPO)),
                          "Al_EDS_sha256":digest(eds),
                          "In_EDS_table":str(in_eds.relative_to(REPO)),
                          "In_EDS_sha256":digest(in_eds)}
    return result


def context(dim):
    orient = ("x_hkl = [0, 0, 1] y_hkl = [1, 0, 0]" if dim == 1 else
              "x_hkl = [1, 0, 0] y_hkl = [-1, 2, 0]")
    periodic = "x = yes" if dim == 1 else "x = yes y = yes z = yes"
    return f"""global {{
    simulate{dim}D {{}}
    crystal_wz {{ {orient} }}
    substrate {{ name = "GaN" }}
    temperature = {TEMP_K}
    temperature_dependent_bandgap = yes
    temperature_dependent_lattice = no
    periodic {{ {periodic} }}
}}
"""


def slab(xy, lo, hi, material, dim):
    shape = (f"line {{ x = [{number(lo)},{number(hi)}] }}" if dim == 1 else
             f"cuboid {{ x = {xy} y = {xy} z = [{number(lo)},{number(hi)}] }}")
    return f'    region {{ {shape} binary {{ name = "{material}" }} }}\n'


def grid_axis(axis, breakpoints):
    points = "\n".join(f"        line {{ pos = {number(x)} spacing = {number(dx)} }}"
                       for x,dx in sorted(dict(breakpoints).items()))
    return f"    {axis}grid {{\n{points}\n    }}\n"


def make_input(materials, g, mode):
    bulk = mode == "bulk"
    dim = 3 if mode in ("QD", "QD_center", "QD_HH") else 1
    run = "run { }" if bulk else "run { strain {} poisson {} quantum {} }"
    regions = '    region { everywhere {} binary { name = "GaN" } contact { name = fermi } }\n'
    grid = ""
    sections = ""
    active = ["GaN"]
    if bulk:
        active = list(materials)
        for j,name in enumerate(active):
            regions += slab(None,j*8,(j+1)*8,name,1)
        breaks = [(0,0.25),(len(active)*8,0.25)]
        quantum = ""
    else:
        active += ["WL_In20"]
        if dim == 3:
            active += ["QD_In25"]
        al = g["AlGaN_nm"]
        al_name = f"Barrier_Al{int(100*g['AlGaN_x'])}"
        if al:
            active += [al_name]
        wl = g["WL_nm"]
        pitch = g["pitch_nm"]
        limit = 3*pitch+8
        n_start = -8
        radius = g["D_nm"]/2
        half_cell = g["lateral_period_nm"]/2
        xy = f"[-{number(half_cell)},{number(half_cell)}]"
        base = f"[-{number(radius)},{number(radius)}]"
        breaks = [(n_start,.9),(0,.50),(limit,.9)]
        if dim == 3:
            sections = 'output { section1D { name = "axis" x = 0 y = 0 } }\n'
            for axis in "xy":
                grid += grid_axis(axis,[(-half_cell,.9),(-radius,.68),(0,.68),(radius,.68),(half_cell,.9)])
        for k in range(3):
            z = k*pitch
            z_wl = z+al
            z_dot = z_wl+wl
            if al:
                regions += slab(xy,z,z_wl,al_name,dim)
            regions += slab(xy,z_wl,z_dot,"WL_In20",dim)
            breaks.extend([(z,.45),(z_wl,.32),(z_dot,.32)])
            if dim == 3:
                top = z_dot+g["h_nm"]
                regions += f'''    region {{
        semiellipsoid {{ base_x = {base} base_y = {base} base_z = [{number(z_dot)},{number(z_dot)}] top = [0,0,{number(top)}] }}
        binary {{ name = "QD_In25" }}
    }}
'''
                breaks.append((top,.42))
        if al:
            regions += slab(xy,3*pitch,3*pitch+al,al_name,dim)
            breaks.extend([(3*pitch,.45),(3*pitch+al,.50)])
        dim_range = (f"x = [{number(n_start)},{number(limit)}]" if dim==1 else
                     f"x = {xy} y = {xy} z = [{number(n_start)},{number(limit)}]")
        if mode in ("QD_center", "QD_HH"):
            z_wl_center = pitch+al
            dot_top = z_wl_center+wl+g["h_nm"]
            decrease = radius+3.5
            quantum_xy = f"[-{number(decrease)},{number(decrease)}]"
            quantum_lo = z_wl_center-2.8
            quantum_hi = min(dot_top+2.8,2*pitch+al-0.4)
            dim_range = f"x = {quantum_xy} y = {quantum_xy} z = [{number(quantum_lo)},{number(quantum_hi)}]"
            g["central_quantum_box_nm"] = {"x":[-decrease,decrease],"y":[-decrease,decrease],
                                           "z":[quantum_lo,quantum_hi]}
        strain_model = 'minimized_strain' if dim == 3 else 'pseudomorphic_strain'
        quantum = f'''
strain {{ {strain_model} {{}} pyro_density = yes piezo_density = yes output_strain_tensor {{}} output_polarization_charge_components {{}} }}
poisson {{ between_fermi_levels {{}} output_potential {{}} }}
quantum {{
    region {{
        name = "active"
        {dim_range}
        Gamma {{ num_ev = 6 }}
        kp_6band {{ num_ev = 8 }}
        overlap_integrals {{ Gamma_KP6 {{}} }}
        transition_energies {{ Gamma_KP6 {{}} }}
        output_wavefunctions {{ max_num = 8 amplitudes = yes probabilities = yes }}
    }}
}}
'''
    grid += grid_axis("x" if dim==1 else "z",breaks)
    if mode == "QD_HH":
        quantum = quantum.replace("kp_6band { num_ev = 8 }", "HH { num_ev = 6 }").replace("Gamma_KP6", "Gamma_HH")
    db = "".join(material_block(name,materials[name],mode=="QD_HH") for name in active)
    return f"""# 2026-12-03 research model. See parameters.json for assumptions.
{context(dim)}
{run}
{sections}
contacts {{ fermi {{ name = fermi bias = 0 }} }}
structure {{
    output_material_index {{}}
    output_region_index {{}}
{regions}}}
grid {{
{grid}}}
classical {{
    Gamma {{}} HH {{}} LH {{}} SO {{}}
    output_carrier_densities {{}}
    output_bandedges {{ averaged = no profiles = "Gamma HH LH SO" }}
    output_bandgap {{}}
}}
{quantum}
database {{
{db}}}
"""


def main():
    source = OUT.parent/DB_PATH
    target = OUT/"params_snapshot.csv"
    shutil.copyfile(source,target)
    with target.open(encoding="utf-8-sig") as f:
        rows = {r["record_id"]:r for r in csv.DictReader(f)}
    used = set()
    materials = {name:derive(fields) for name,fields in make_materials(rows,used).items()}
    g = geometry()
    (OUT/"material_check.nnp").write_text(make_input(materials,None,"bulk"))
    for sample, fields in g.items():
        for mode in ("WL","QD","QD_center","QD_HH"):
            (OUT/f"{sample}_{mode}.nnp").write_text(make_input(materials,fields,mode))
    (OUT/"parameters.json").write_text(json.dumps({
        "temperature_K":TEMP_K,"params_sha256":digest(target),"params_record_ids":sorted(used),
        "materials":materials,"geometry":g,
        "methods":{"mixing":"Linear unless an explicitly selected bowing record applies.",
                   "VBO":"Interpolate VBM relative to GaN, then subtract the largest k=0 wurtzite splitting term. delta=(Delta_cr,Delta_so/3,Delta_so/3).",
                   "piezo":"Interpolate d and C, then e=d*C with 1e-3 factor. Use the signs stated in the reference table along the modeled +c direction.",
                   "representative_TEM":"Paired record closest to median diameter and height after IQR scaling, independently for each trial sample. 1541 selection pool includes its two file groups; the chosen row gives its group.",
                   "layer_geometry":"GaN cap = median Al-band pitch minus Al apparent FWHM and WL proxy. 1537 cap uses nominal 12 nm. Three QDs are vertically aligned by assumption. Both z ends have GaN padding; all axes periodic.",
                   "conditions":"15 K independent electron Gamma and 6-band valence; freeze lattice temperature dependence, no doping or excited-carrier model. 1D counterpart removes dots for WL-only band structure.",
                   "supplemental_db_values":"Parser-required values in all virtual materials are optical epsilon 5.29 and classical HH/LH/SO masses as in vendor GaN. These masses do not set the quantized hole masses. Verify classically computed densities remain negligible. Density and mobility syntax entries use the vendor GaN placeholders 5316 kg/m3 and 100 cm2/V/s with exponent 1. Static elasticity and zero-current runs do not use them. GaN recombination syntax entries shown in the run input are inactive. No optical-spectrum solver uses the optical epsilon.",
                   "QD_HH_alternative":"Single unmixed HH branch with m_l=-1/(A1+A3) and m_t=-1/(A2+A4); used as a separately named calculation variant if the 6-band diagonalization is slow, without changing geometry, material offsets, elastic or polarization inputs.",
                   "optics":"Single-particle energy difference and electron-valence envelope overlaps. No Bloch momentum, exciton binding or emitted spectrum."}
    },indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8")
    for s,p in g.items():
        print(s,{k:p[k] for k in ("D_nm","h_nm","WL_nm","GaN_nm","AlGaN_nm","pitch_nm")})


if __name__ == "__main__":
    main()

