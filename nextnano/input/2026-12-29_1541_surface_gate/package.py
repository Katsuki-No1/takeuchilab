"""Collect immutable inputs and small evidence. Raw license, installation and logs stay local."""
from prepare import P,O,sha
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from tempfile import TemporaryDirectory
import sys,subprocess,json
base=Path('nextnano/input')/P.name
target=O/'1541_surface_gate_2026-12-29.zip'
with ZipFile(target,'w',compression=ZIP_DEFLATED) as z:
    for p in sorted(P.iterdir()):
        if p.is_file() and p.suffix in ['.py','.md','.nnp','.ps1','.json','.csv'] and p.name!='package.py':
            z.write(p,base/p.name)
    z.writestr('START_HERE.md','[試料1541の実行手順]('+base.as_posix()+'/README.md)\n\nZIP全体を展開し、上記フォルダでPowerShellを開きます。evidenceは参考値です。先にPilot、高性能PCでのみMainを実行します。\n')
    for n in ['gate_trap_pilot.json','gate_pin_pilot.json','tests.txt','visualize/gate.png','visualize/bands.png','diagnostics.json']:
        z.write(O/n,'evidence/'+n)
    text=(O/'README.md').read_text().replace('../../input/'+P.name+'/','../'+base.as_posix()+'/')
    text=text.replace('../../../TEM_QD/output/2026-12-29_1541_clearance/README.md','visualize/clearance.png')
    text=text.replace('recheck/nextnano/output/'+P.name+'/gate_trap_pilot.json','recheck.json')
    import re
    text=re.sub(r'\]\(</mnt/c/[^>]+>\)','](../'+base.as_posix()+'/reference.json)',text)
    z.writestr('evidence/README.md',text)
    z.write(O/'recheck/nextnano/output'/P.name/'gate_trap_pilot.json','evidence/recheck.json')
    z.write(P.parents[2]/'TEM_QD/output/2026-12-29_1541_clearance/visualize/clearance.png','evidence/visualize/clearance.png')
with TemporaryDirectory() as tmp,ZipFile(target) as z:
    assert z.testzip() is None
    assert not any(n.lower().endswith(('.lic','.exe','.log','.dll')) for n in z.namelist())
    z.extractall(tmp)
    d=Path(tmp)/base
    subprocess.run([sys.executable,'prepare.py'],cwd=d,check=True)
    subprocess.run([sys.executable,'test_gate.py'],cwd=d,check=True)
    for p in P.glob('*.nnp'): assert sha(d/p.name)==sha(p)
    for stage in ['pilot','first','final']:
        p=subprocess.run([sys.executable,'evaluate.py','--stage',stage],cwd=d,capture_output=True,text=True)
        assert p.returncode==1 and 'STOP trap' in p.stdout and 'copy_complete' in p.stdout,p
        print('Empty data: STOP',stage)
    print(len(z.namelist()),'entries checked')
print(sha(target),target.name)
