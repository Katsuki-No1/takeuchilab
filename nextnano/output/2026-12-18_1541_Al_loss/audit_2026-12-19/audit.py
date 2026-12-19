"""Audit existing 2026-12-18 results only. Does not invoke a solver."""
import sys,json,re
from pathlib import Path
import numpy as np
out=Path(__file__).resolve().parent
d=out.parent
root=d.parents[2];inp=root/'nextnano/input'/d.name
sys.path.insert(0,str(d))
from al_profiles import R,mean8,cfg,sha
viz=out/'visualize';viz.mkdir(exist_ok=True)
files={}
def logpath(p):
    files[str(p.relative_to(root))]=sha(p)
    return p
def field(p):
    return R.field(logpath(p))
for p in [inp/'variants.json',inp/'params_snapshot.csv',inp/'build.py',d/'branch.py',d/'al_profiles.py',d/'branching.json',Path(__file__)]:logpath(p)
assert sha(inp/'params_snapshot.csv')==cfg['params_sha256']
profiles=json.loads(logpath(d/'profiles.json').read_text())
assert sha(d/'profiles.json')==json.loads((d/'branching.json').read_text())['profiles_sha']
def predict(px,py,pz,x,y,z,phi):
 def half(a):
  return (a[:-1]+a[1:])*.5
 v=np.zeros_like(phi)
 dx,dy,dz=[np.diff(a) for a in [x,y,z]]
 for k in [0,1]:
  for j in [0,1]:
   for i in [0,1]:
    v[k:k+len(dz),j:j+len(dy),i:i+len(dx)]+=((2*i-1)*px*dz[:,None,None]*dy[None,:,None]+(2*j-1)*py*dz[:,None,None]*dx[None,None,:]+(2*k-1)*pz*dx[None,None,:]*dy[None,:,None])*.25
 return v[1:-1,1:-1,1:-1]/(half(dz)[:,None,None]*half(dy)[None,:,None]*half(dx)[None,None,:]*1.602176634e-4)

def run(name):
    q=d/name;st=q/'Strain';bias=q/'bias_00000'
    assert sha(logpath(q/(name+'.nnp')))==sha(logpath(inp/(name+'.nnp')))==cfg['cases'][name]['sha256']
    text=(inp/(name+'.nnp')).read_text()
    log=logpath(d/(name+'.log')).read_text(encoding='utf-8-sig')
    logpath(q/'simulation_input.txt')
    assert 'DONE.' in log and log.count('direction:  periodic')==3
    assert 'fermi bias = 0' in text and 'doping' not in text
    rot=np.array([[float(a) for a in row.split(',')] for row in log.split('Rotation Matrix')[1].splitlines()[1:4]])
    np.testing.assert_allclose(rot,np.eye(3))
    counts={key:float(v) for key,v in re.findall(r'^(.+?):\s+([-+.0-9e]+)\s+e',logpath(bias/'total_charges.txt').read_text(),re.M)}
    assert counts['ionized donors']==counts['ionized acceptors']==0
    mat=cfg['cases'][name]['materials']
    for n,m in mat.items():
        block=text.split('name = "'+n+'"')[-1]
        for k in ('Psp','e31','e33','e15'):
            key='p1' if k=='Psp' else k
            value=float(re.search(r'\b'+key+r'\s*=\s*([-0-9.]+)',block)[1])
            np.testing.assert_allclose([m[k],value],.4*cfg['unscaled'][n][k],rtol=0,atol=1e-9)
    for p in [q/'Structure/materials.fld',q/'Structure/material_indices.txt',bias/'bandedges.fld']:logpath(p)
    (X,Y,Z),names,ec,ev=R.device(q)
    (x,y,z),(phi,)=field(bias/'potential.fld')
    _,(xx,yy,zz,xy,xz,yz)=field(st/'strain_simulation.fld')
    _,(rho,)=field(st/'polarization_charge_density_piezo.fld')
    _,(pyro,)=field(st/'polarization_charge_density_pyro.fld')
    assert np.all(phi[0]==phi[-1])
    def prop(k):return sum((names==n)*r[k] for n,r in mat.items())
    pz=prop('e31')*(xx+yy)+prop('e33')*zz
    ps=prop('Psp');px=2*prop('e15')*xz;py=2*prop('e15')*yz
    def average(a):return np.average(np.average(a,axis=2,weights=np.diff(x)),axis=1,weights=np.diff(y))
    def surf(a):return np.trapezoid(np.trapezoid(a,x=x,axis=2),x=y,axis=1)/np.ptp(x)/np.ptp(y)
    pzav=average(pz);pav=average(ps)
    scale=(np.diff(z)[1:]+np.diff(z)[:-1])/2*1.602176634e-4
    rhov=surf(rho)[1:-1]*scale;pyrv=surf(pyro)[1:-1]*scale
    np.testing.assert_allclose(-np.diff(pzav),rhov,atol=1e-12)
    np.testing.assert_allclose(-np.diff(pav),pyrv,atol=1e-12)
    pred=predict(px,py,pz,x,y,z,phi)
    v=rho[1:-1,1:-1,1:-1]
    rel=np.linalg.norm(pred-v)/np.linalg.norm(v)
    assert rel<1e-9
    ix=np.argmin(abs(X));iy=np.argmin(abs(Y));iw=np.argmin(abs(X-19.5))
    col=(slice(None),iy,ix);edge=(slice(None),iy,iw)
    iy0=np.argmin(abs(y));ix0=np.argmin(abs(x));axis=(slice(None),iy0,ix0)
    intervals=[];mat1=names[col]
    cuts=np.r_[0,np.flatnonzero(mat1[1:]!=mat1[:-1])+1,len(Z)]
    for a,b in zip(cuts,cuts[1:]):intervals.append([mat1[a],z[a],z[b]])
    assert len([i for i in intervals if i[0]=='QD_In40'])==3
    volume=np.diff(z)[:,None,None]*np.diff(y)[None,:,None]*np.diff(x)[None,None,:]
    dens={}
    for c in ('electron','hole'):
        _,(n,)=field(bias/('density_'+c+'.fld'))
        number=np.sum(mean8(n)*volume)*.001
        np.testing.assert_allclose(number,abs(counts[c+'s']),rtol=1e-6)
        dens[c]=dict(total=number,mean_cm3=number/volume.sum()*1e21,axis_cm3=n[axis]*1e18)
    barriers=[(s['s'],s['W']['down']['barrier']*1e3,s['W']['up']['barrier']*1e3)
        for s in profiles['cases'][name]['scans'] if s['carrier']=='h' and s['x_ref']==19.5 and s['window']==[3.5,3.5] and s['reach']==1.5]
    assert len(barriers)==4
    return dict(rot=rot,intervals=intervals,charges=counts,density=dens,barriers=barriers,box=cfg['cases'][name]['geometry']['central_quantum_box_nm'],
        z=z,Z=Z,phi=phi[axis],Ec=ec[col],Ev=ev[col],potential_join_max_V=np.max(abs(phi[0]-phi[-1])),
        pz=pz[col],pz_out=pz[edge],psp=ps[col],x=X[ix],y=Y[iy],x_out=X[iw],mat_out=names[edge],
        Pz_mean=pzav,Ps_mean=pav,rho_axis=rho[axis],rho_pred=pred[:,iy0-1,ix0-1],charge_pz=rhov,charge_ps=pyrv,rel_3d=rel,
        eps_center=[xx[col],yy[col],zz[col]],eps_out=[xx[edge],yy[edge],zz[edge]],cell_V_nm3=volume.sum())
cases={k:run(k) for k in ['Al00','Al10','Al20']}
(out/'audit.json').write_text(json.dumps(dict(files=files,cases=cases),ensure_ascii=False,indent=1,default=lambda x:x.tolist(),allow_nan=False))
print([(k,b['rel_3d'],b['density']['hole']['mean_cm3']) for k,b in cases.items()])
