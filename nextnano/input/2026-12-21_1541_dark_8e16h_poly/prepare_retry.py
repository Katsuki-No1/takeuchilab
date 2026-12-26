"""Rebuild the 8/16 input with fixed polynomial preconditioning."""
from pathlib import Path
import hashlib, json, shutil

here = Path(__file__).resolve().parent
src = here.parent / '2026-12-19_1541_dark_8e16h'
manifest = json.loads((src/'variants.json').read_text())
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(src/'Al10.nnp')==manifest["cases"]["Al10"]["sha256"]
before=(src/'Al10.nnp').read_text()
text=before
for n,band in [(8,"Gamma"),(16,"kp_6band")]:
    pattern=band+' { num_ev = '+str(n)+' }'
    assert text.count(pattern)==1
    text=text.replace(pattern,pattern[:-1]+'arpack { preconditioner = polynomial } }')
assert text.replace('arpack { preconditioner = polynomial } ','')==before
for name in ['bulk.nnp','Al00.nnp','Al20.nnp','material_reference.md','params_snapshot.csv','conditions.json','check_bulk.py','run.ps1','monitor.ps1']:
    if (here/name).exists():raise FileExistsError(name)
    shutil.copyfile(src/name,here/name)
(here/"Al10.nnp").write_text(text)
assert sha(here/'bulk.nnp')==manifest['bulk']['sha256']
case=manifest["cases"]["Al10"]
manifest['device_requested']='Al10'  # Other files retained only for five-material bulk verification.
manifest['prior_run_id']=src.name
manifest['preconditioner']='polynomial for Gamma and kp_6band. Unchanged physics, mesh, occupations and SP residual target.'
manifest['retry_script_sha256']=sha(Path(__file__))
case['prior_sha256']=case['sha256']
case['sha256']=sha(here/'Al10.nnp')
(here/'variants.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
