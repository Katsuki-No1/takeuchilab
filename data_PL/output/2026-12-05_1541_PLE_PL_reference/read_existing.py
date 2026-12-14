from pathlib import Path
import hashlib
import json
import openpyxl

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
BASE = REPO / "outputs" / "学会で使用するdata" / "1541温度依存性"
SOURCE = BASE / "3stage_PL_spectora_background_corrected.xlsx"
BOOK = openpyxl.load_workbook(SOURCE,read_only=True,data_only=True)
meta = list(BOOK["summary"].values)
data = {}
for header_and_values in meta[1:]:
    row = dict(zip(meta[0],header_and_values))
    temp = int(row["temperature_K"])
    spectrum = list(BOOK[f"{temp}K"].values)
    nm, early, middle, late = zip(*spectrum[1:])
    counts=[a+b+c for a,b,c in zip(early,middle,late)]
    photons=[1239.841984332/n for n in nm]
    peak=max(range(len(counts)),key=counts.__getitem__)
    data[str(temp)]={"source_metadata":row,"sheet":f"{temp}K","wavelength_nm":nm,
                     "photon_energy_eV":photons,"integrated_counts_per_original_bin":counts,
                     "maximum_energy_eV":photons[peak],"maximum_wavelength_nm":nm[peak],"maximum_index0":peak}
(HERE/"spectra.json").write_text(json.dumps({
    "source":str(SOURCE.relative_to(REPO)),"sha256":hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
    "operation":"Sum the three precomputed background-subtracted windows per wavelength bin. Keep all original bins, negative counts and their units. Convert bin centres hc/lambda. No new baseline, smoothing, averaging, clipping, fit or normalization. No Jacobian because counts stay per original bin.",
    "data":data},indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8")

