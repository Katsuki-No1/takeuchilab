"""Check the six-material 25 K unstrained stack before any 3D run."""
from pathlib import Path
from runpy import run_path
import hashlib
import json
import numpy as np

out = Path(__file__).resolve().parent
inputs = out.parents[1]/"input"/out.name
manifest = json.loads((inputs/"variants.json").read_text())
checker = run_path(str(out.parent/"2026-12-06_1541_QD_In_sensitivity/analyze.py"))["verified_qd_values"]
folder = out/"bulk"
assert (folder/"copy_complete.txt").exists()
assert hashlib.sha256((folder/"bulk.nnp").read_bytes()).hexdigest()==manifest["bulk"]["sha256"]
params = {k:v for c in manifest["cases"].values() for k,v in c["materials"].items()}
bands = np.loadtxt(folder/"bias_00000/bandedges.dat",skiprows=1)
result = {}
for j,k in enumerate(manifest["bulk"]["order"]):
    p=params[k]
    check=checker(folder,k,p,25)
    block=bands[(bands[:,0]>8*j+.5)&(bands[:,0]<8*(j+1)-.5)]
    v=block[:,2:5].max(axis=1)
    assert len(v)>0
    np.testing.assert_allclose(v,p["Evmax"],atol=1e-7)
    np.testing.assert_allclose(block[:,1]-v,p["gap_at_T"],atol=1e-7)
    result[k]=dict(echo=check,range_nm=[8*j+.5,8*(j+1)-.5],rows=len(v),
                   VBM_eV=v[0],Eg_eV=block[0,1]-v[0])
    print(k,v[0],block[0,1]-v[0],check["Psp"],check["e31"],check["e33"])
(out/"bulk_verified.json").write_text(json.dumps(result,indent=2)+"\n")
