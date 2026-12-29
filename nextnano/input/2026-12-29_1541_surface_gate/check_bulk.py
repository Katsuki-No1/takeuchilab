"""Verify native nextnano++ materials, band edges and splittings, on this PC."""
from prepare import ref as m,O as out,validate_materials,sha,write
import numpy as np
import re

def completed(name,digest):
    d=out/name
    if (d/'copy_complete.txt').read_text().strip()!='complete' or sha(d/(name+'.nnp'))!=digest:
        raise ValueError(name+' input or copy mismatch')
    if (d/'job_done.txt').read_text().strip()!='Calculation successfully completed.':
        raise ValueError(name+' job incomplete')
    log=(out/(name+'.log')).read_text(encoding='utf-8-sig')
    if not log.startswith('Exit code: 0\n') or 'DONE.' not in log or (out/(name+'.memory.csv.stop.txt')).exists():
        raise ValueError(name+' solver or memory stop')
    return log

def verify():
    validate_materials()
    completed('bulk',m['bulk']['sha256'])
    data=np.loadtxt(out/"bulk/bias_00000/bandedges.dat",skiprows=1)
    db=(out/"bulk/simulation_database.txt").read_text(encoding='utf8')
    materials={k:v for c in m['cases'].values() for k,v in c['materials'].items()}
    result={}
    for i,k in enumerate(m['bulk']['order']):
        v=materials[k]
        part=db.split('binary_wz{\n    name = "'+k+'"')[1].split('\n}')[0]
        a,b,_=v["delta"]
        t=(a-b)/2
        split=np.sort(np.array([a+b,t+np.sqrt(t**2+2*b*b),t-np.sqrt(t**2+2*b*b)])+v["bandoffset"])
        pts=data[(data[:,0]>8*i+.5)&(data[:,0]<8*i+7.5)]
        if not len(pts) or not np.isfinite(pts).all(): raise ValueError(k+' invalid band data')
        vb=pts[:,2:5].max(axis=1)
        np.testing.assert_allclose(vb,v['Evmax'],atol=1e-7,rtol=0)
        np.testing.assert_allclose(pts[:,1]-vb,v['gap_at_T'],atol=1e-7,rtol=0)
        error=np.max(np.abs(np.sort(pts[:,2:5],axis=1)-split))
        if not error<1.e-7: raise ValueError(k+' split error')
        check={}
        for col in ("e31","e33","e15","p1","c11","c13","c33","c44"):
            number=float(re.search(r'\s'+col+r' = (\S+)',part)[1])
            expected=v[dict(p1="Psp").get(col,col.upper() if col.startswith("c") else col)]
            np.testing.assert_allclose(number,expected,rtol=1e-7,atol=1e-10)
            check[col]=number
        result[k]=dict(split_error_eV=error,db=check,points=len(pts),Evmax_eV=vb[0],gap_eV=pts[0,1]-vb[0])
    return result

if __name__=='__main__':
    result=verify()
    write(out/'bulk_verified.json',result)
    print('Verified materials:',list(result))
