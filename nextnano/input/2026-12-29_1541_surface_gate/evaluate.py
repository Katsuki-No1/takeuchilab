"""Check raw nextnano++ data against the exact staged inputs."""
from prepare import P,O,ref,read,write,sha,g,top,geometry,validate_materials,make,cases
import numpy as np
import re, json, csv, sys

def require(ok,msg):
    if not ok: raise ValueError(msg)

def field(path, components=None):
    with path.open("rb") as src:
        head=src.read(16384)
    finish=re.search(rb"(?m)^coord 3 [^\r\n]+",head).end()
    head=head[:finish].decode("ascii")
    dims=tuple(int(re.search(rf"(?m)^dim{k}\s*=\s*(\d+)",head)[1]) for k in (1,2,3))
    require(re.search(r"(?m)^data\s*=\s*double",head),str(path))
    arrays={}
    for key, num, offset in re.findall(r"(?m)^(variable|coord) (\d+) .*?skip=(\d+) offset=0 stride=1",head):
        if key=="variable" and components is not None and int(num) not in components:
            continue
        shape=dims[::-1] if key=="variable" else (dims[int(num)-1],)
        arrays[key,int(num)]=np.memmap(path,mode="r",dtype="<f8",offset=int(offset),shape=shape)
    coords=tuple(arrays["coord",k] for k in (1,2,3))
    require(all(np.all(np.diff(axis)>0) for axis in coords),str(path))
    return coords,tuple(arrays[key] for key in sorted(arrays) if key[0]=="variable")


def structure(device):
    case=ref["cases"]["Al10"]
    st=device/"Structure"
    strain=device/"Strain"
    labels={int(k):v for k,v in (line.split() for line in (st/"material_indices.txt").read_text().splitlines()[1:] if line.strip())}
    (X,Y,Z),(idx,)=field(st/"materials.fld")
    _,(xx,yy,zz,xy,xz,yz)=field(strain/"strain_simulation.fld")
    (x,y,z),(piezo,)=field(strain/"polarization_charge_density_piezo.fld")
    _,(pyro,)=field(strain/"polarization_charge_density_pyro.fld")
    def prop(k):
        return sum((idx==n)*case["materials"][labels[n]][k] for n in np.unique(idx))
    
    def mean_plane(v):
        return np.average(np.average(v,axis=2,weights=np.diff(x)),axis=1,weights=np.diff(y))
    
    def surf(v):
        return np.trapezoid(np.trapezoid(v,x=x,axis=2),x=y,axis=1)/np.ptp(x)/np.ptp(y)
    
    pz=prop("e31")*(xx+yy)+prop("e33")*zz
    sp=prop("Psp")
    scale=(z[2:]-z[:-2])*.5*1.602176634e-4
    result={}
    for name,P,rho in [("piezo",pz,piezo),("pyro",sp,pyro)]:
        predicted=-np.diff(mean_plane(P))
        actual=surf(rho)[1:-1]*scale
        error=float(np.max(abs(predicted-actual)))
        result[name+"_max_error_C_m2"]=error
        require(error<1e-9, name+" polarization mismatch "+str(error))
    geom=case["geometry"]
    result["WL"]=[]
    for i in range(3):
        mid=geom["pitch_nm"]*i+geom["AlGaN_nm"]+geom["WL_nm"]/2
        k=int(np.argmin(abs(Z-mid)))
        require([labels[n] for n in np.unique(idx[k])]==["WL_In10"],"WL discontinuity")
        rows=[j for j in range(len(Z)) if abs(Z[j]-mid)<.5 and np.all(idx[j]==idx[k,0,0])]
        result["WL"].append(dict(layer=i+1,selected_cell_z_nm=Z[k],z_cells=rows,
                                 x_span_nm=[x[0],x[-1]],y_span_nm=[y[0],y[-1]]))
    result["grid_points_xyz"]=[len(x),len(y),len(z)]
    mask=idx==next(i for i,n in labels.items() if n=="QD_In40")
    planes=np.flatnonzero(mask.any(axis=(1,2)))
    require(len(planes)>0 and (np.diff(planes)>1).sum()==2,"Not three separate dot layers")
    require(not any(mask.take([0,-1],axis=k).any() for k in (1,2)),"Periodic boundary touches QD")
    result["dot_cells"]=int(mask.sum())
    require(np.isclose(np.ptp(x),period) and np.isclose(np.ptp(y),period),'incorrect lateral period')
    al=idx==next(i for i,n in labels.items() if n=='Barrier_Al10')
    ga=idx==next(i for i,n in labels.items() if n=='GaN')
    result['layers']=[]
    for j,group in enumerate(np.split(planes,np.flatnonzero(np.diff(planes)>1)+1)):
        last=int(group[-1])
        next_al=int(np.flatnonzero((Z>Z[last]) & al.all(axis=(1,2)))[0])
        space=next_al-last-1
        require(space>=2 and np.all(ga[last+1:next_al]),'less than two GaN cells above dot')
        widths=[]
        for axis,coords in [(1,y),(2,x)]:
            occupied=np.flatnonzero(mask[group].any(axis=(0,3-axis)))
            widths.append(float(np.ptp(coords)-(coords[occupied[-1]+1]-coords[occupied[0]])))
            require(widths[-1]>=MIN_XY and len(coords)-1-len(occupied)>=2,'lateral grid gap')
        gap=float(z[next_al]-z[last+1])
        require(gap>=MIN_Z,'thin GaN in realized mesh')
        result['layers'].append(dict(z_GaN_cells=space,GaN_nm=gap,periodic_gap_yx_nm=widths))
    result['mesh_slice']={'x_nm':x.tolist(),'z_nm':z.tolist(),'y_nm':float(Y[len(Y)//2]),
          'labels':labels,'cells':idx[:,len(Y)//2,:].astype(int).tolist()}
    return result

from check_bulk import completed, verify
from prepare import period,barrier,pitch,height,wl,MIN_XY,MIN_Z
import argparse
MODELS={'pin':('mix32','mix50','full32','full50'),
        'trap':('trap40','trap50','fineTrap40','fineTrap50')}
LIMIT={'residual':1e-3, 'potential_residual_V':1e-4,'tail_carriers':.001,
       'change_E_eV':.001,'change_potential_V':.001,'change_N_rel':.01,'change_N_abs':.001}
def validated(name):
    recipe=cases[name]
    entry=read(P/'variants.json')['cases'][name]
    path=P/(name+'.nnp')
    require(path.read_bytes()==make(**recipe).encode() and sha(path)==entry['sha256'],name+' input mismatch')
    return entry['sha256']

def read_table(file):
    a=np.loadtxt(file,skiprows=1,ndmin=2)
    require(len(a) and np.isfinite(a).all(),str(file)+' missing or nonfinite')
    return a

def check_iterations(arr,log,cycles):
    require(arr.shape[1]==5 and np.isfinite(arr).all() and (arr>=0).all(),'bad iteration table')
    require(np.array_equal(arr[:,0],np.arange(1,len(arr)+1)), 'iteration numbering')
    inc=np.diff(arr[:,1],prepend=0)
    require(np.isin(inc,[0,1]).all(),'bad exact counter')
    fail=[]
    if 'SOLVING QUANTUM-POISSON FINISHED' not in log or re.search(
            r'failed to converge|maximum number of iterations exceeded|not converged|convergence failed',log,re.I):
        fail.append('solver')
    if len(arr)>=cycles: fail.append('iteration_limit')
    if inc[-1]!=1: fail.append('approximate_final')
    for v,key in zip(arr[-1,2:],('electron','hole','potential')):
        if v>=(LIMIT['potential_residual_V'] if key=='potential' else LIMIT['residual']): fail.append(key+'_residual')
    return fail

def inspect(name):
    cfg=cases[name]
    log=completed(name,validated(name))
    device=O/name
    bias=device/'bias_00000'
    result={'input':cfg,'sha256':sha(device/(name+'.nnp')),'structure':structure(device),
            'seconds':float(re.search(r'Wall seconds: (\S+)',log)[1].replace(',','.'))}
    with (O/(name+'.memory.csv')).open(encoding='utf-8-sig') as f:
        mem=list(csv.DictReader(f))
    result['observed_peak_MiB']=max([int(row['peak_ws_bytes']) for row in mem] or [0])/2**20
    txt=(bias/'total_charges.txt').read_text()
    result['charges_e']={k:float(v) for k,v in re.findall(r'(?m)^([^:\n]+):\s+(\S+)\s+e$',txt)}
    occ=-result['charges_e']['ionized acceptors']/(period*1.e-7)**2
    result['occupied_acceptors_cm2']=occ
    if 'sheet' in cfg:
        require(0<occ<=cfg['sheet']*1.00001,'surface occupancy inconsistent')
    b=read_table(bias/'bandedges_1d_axis.dat')
    z_end=top+cfg.get('cap',0)-(.20 if cfg['pin'] else 0)
    den=read_table(bias/'density_electron_1d_axis.dat')
    result['axis_z_density_nm_1e18_cm3']=den[(den[:,0]>=2*pitch)&(den[:,0]<=z_end+1e-6),:2].tolist()
    result['axis_z_Ec_nm_eV']=b[(b[:,0]>=2*pitch)&(b[:,0]<z_end),:2].tolist()
    def point(z):
        pt=b[np.argmin(abs(b[:,0]-z))]
        require(abs(pt[0]-z)<1e-5,'missing band edge')
        return pt[:2].tolist()
    result['Ec_points']={'inside_QD':point(2*pitch+barrier+wl+height-.0002),
                         'inside_Al':point(3*pitch+.0002),
                         'near_outer_Al':point(top-.2002) if not cfg.get('cap') else point(top-.0002)}
    if cfg.get('classical'):
        require(not re.search('failed to converge|maximum number of iterations exceeded',log,re.I),'Poisson failure')
        return result
    arr=read_table(bias/'iteration_quantum_poisson.dat')
    fail=check_iterations(arr,log,cfg['cycles'] if 'cycles' in cfg else 30)
    result['iterations']=arr.tolist()
    result['active_points']=int(re.findall(r'Number of unique grid points:\s+(\d+)',log)[-1])
    for key,band,side in [('e','Gamma','lower'),('h','kp6','upper')]:
        path=bias/'Quantum'/'active'/band
        counts=list(map(int,re.findall(r'used '+side+r' eigenvalues:\s+(\d+)',log)))
        require(counts and set(counts)=={cfg[key]},'solver state counts '+key)
        spectrum=read_table(path/'energy_spectrum_k00000.dat')
        occupation=read_table(path/'occupation.dat')
        for a in [spectrum,occupation]:
            require(a.shape==(cfg[key],2) and np.array_equal(a[:,0],np.arange(1,cfg[key]+1)), 'state count '+key)
        E=spectrum[:,1]
        n=occupation[:,1]
        require((n>=0).all() and (np.diff(E)*(1 if key=='e' else -1)>=-1e-8).all(),'occupation or ordering '+key)
        result[key]=dict(E_eV=E.tolist(),occupations=n.tolist(),N=n.sum(),tail=n[-1],edge=E[0])
        if n[-1]>=LIMIT['tail_carriers']: fail.append('tail_'+key)
    result['E_e1_minus_h1_eV']=result['e']['edge']-result['h']['edge']
    result['fails']=fail
    return result

def compare(names,rows):
    a,b=names
    r,s=rows[a],rows[b]
    fail=[n+':'+k for n in names for k in rows[n]['fails']]
    coords,u=field(O/a/'bias_00000/potential.fld')
    xyz,v=field(O/b/'bias_00000/potential.fld')
    require(all(np.array_equal(c,d) for c,d in zip(coords,xyz)) and len(u)==len(v)==1,'mesh mismatch')
    delta={'max_abs_dV_V':float(np.max(abs(u[0]-v[0]))),
           'dEgap_eV':s['E_e1_minus_h1_eV']-r['E_e1_minus_h1_eV']}
    if not delta['max_abs_dV_V']<LIMIT['change_potential_V']: fail.append('potential_shift')
    if abs(delta['dEgap_eV'])>=LIMIT['change_E_eV']: fail.append('gap_shift')
    for k in ['e','h']:
        dE=s[k]['edge']-r[k]['edge']
        dN=s[k]['N']-r[k]['N']
        delta[k]=dict(dE1_eV=dE,dN=dN)
        if abs(dE)>=LIMIT['change_E_eV']: fail.append(k+'_energy_shift')
        if abs(dN)>=max(LIMIT['change_N_abs'],LIMIT['change_N_rel']*s[k]['N']): fail.append(k+'_charge_shift')
    return dict(pair=names,delta=delta,fails=fail,passed=not fail)

def gate(model,stage):
    a,b,c,d=MODELS[model]
    required={'pilot':[a,b],'first':[a,b,c],'final':[a,b,c,d]}[stage]
    validated(c)
    validated(d)
    rows={n:inspect(n) for n in required}
    r=dict(sample='1541',model=model,stage=stage,scope='numerical sensitivity only',materials=verify(),
           conditions=LIMIT,geometry=geometry(),results=rows)
    tests=[compare((a,b),rows)]
    if stage=='first': tests.append(dict(single=c,fails=rows[c]['fails'],passed=not rows[c]['fails']))
    if stage=='final': tests.append(compare((c,d),rows))
    r.update(tests=tests,passed=all(t['passed'] for t in tests))
    return r

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--model',choices=MODELS,default='trap')
    parser.add_argument('--stage',choices=['pilot','first','final'],default='pilot')
    args=parser.parse_args()
    O.mkdir(exist_ok=True,parents=True)
    dst=O/('gate_'+args.model+'_'+args.stage+'.json')
    try:
        report=gate(args.model,args.stage)
        write(dst,report)
    except Exception as err:
        report={'passed':False,'error':str(err)}
        write(dst,report)
    print('PASS' if report['passed'] else 'STOP',args.model,args.stage,
          json.dumps(report.get('tests',report.get('error')),ensure_ascii=True))
    return 0 if report['passed'] else 1

if __name__=='__main__': sys.exit(main())
