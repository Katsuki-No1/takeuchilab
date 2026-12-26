from pathlib import Path
import numpy as np, json,re
base=Path(__file__).resolve().parent
m=json.loads((base/"variants.json").read_text())
out=base.parents[1]/"output"/base.name
data=np.loadtxt(out/"bulk/bias_00000/bandedges.dat",skiprows=1)
db=(out/"bulk/simulation_database.txt").read_text()
materials={k:v for c in m['cases'].values() for k,v in c['materials'].items()}
result={}
for i,k in enumerate(m['bulk']['order']):
    v=materials[k]
    part=db.split('binary_wz{\n    name = "'+k+'"')[1].split('\n}')[0]
    a,b,_=v["delta"]
    t=(a-b)/2
    split=np.sort(np.array([a+b,t+np.sqrt(t**2+2*b*b),t-np.sqrt(t**2+2*b*b)])+v["bandoffset"])
    pts=data[(data[:,0]>8*i+.5)&(data[:,0]<8*i+7.5)]
    error=np.max(np.abs(np.sort(pts[:,2:5],axis=1)-split))
    assert error<1.e-7
    check={}
    for col in ("e31","e33","e15","p1","c11","c13","c33","c44"):
        number=float(re.search(r'\s'+col+r' = (\S+)',part)[1])
        expected=v[dict(p1="Psp").get(col,col.upper() if col.startswith("c") else col)]
        np.testing.assert_allclose(number,expected,rtol=1e-7,atol=1e-10)
        check[col]=number
    result[k]=dict(split_error_eV=error,db=check,points=len(pts))
print({k:v['split_error_eV'] for k,v in result.items()})
(out/'material_check.json').write_text(json.dumps(result,indent=2))
