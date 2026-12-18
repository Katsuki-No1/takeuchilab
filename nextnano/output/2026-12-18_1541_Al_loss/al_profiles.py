"""1541 at 300 K. Separate branching after WL arrival from loss per initially populated QD."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
from scipy.linalg import eigh_tridiagonal
OUT=Path(__file__).resolve().parent
root=OUT.parents[2]
IN=root/'nextnano/input'/OUT.name
previous=OUT.parent/'2026-12-17_1541_QCSE_SP'
sys.path.insert(0,str(previous))
from states import R,lib,sha,KB
from transport import mean8
verify=lib['LIB']['verified_qd_values']
cfg=json.loads((IN/'variants.json').read_text())
g=cfg['cases']['Al10']['geometry']
p=g['pitch_nm'];w=p+g['AlGaN_nm'];b=w+1;top=b+g['h_nm']
T=300
kT=KB*T
obs=root/'data_PL/output/2026-12-10_CWPL_recapture_comparison/comparison.json'
prior=json.loads((previous/'condition.json').read_text())
scales=[0.,prior['summary']['cw']['source_fraction'],prior['summary']['dark']['source_fraction'],.4]
def expE(v):
    return np.exp(-max(0,v)/kT)
def lowest(z,v,m,labels,window):
    a=int(np.argmin(abs(z-w+window[0])));j=int(np.argmin(abs(z-b-window[1])))
    dz=np.diff(z[a:j+1])
    wt=(dz[:-1]+dz[1:])*.5
    kin=.0380998212/m[a:j]/dz
    vv=v[a:j]*dz/2
    val,vec=eigh_tridiagonal((kin[1:]+kin[:-1]+vv[1:]+vv[:-1])/wt,
         -kin[1:-1]/np.sqrt(wt[1:]*wt[:-1]),select='i',select_range=(0,0))
    rho=np.pad(vec[:,0]**2/wt,(1,1))
    weight=(rho[1:]+rho[:-1])*dz/2
    assert abs(weight.sum()-1)<1e-8
    return float(val[0]),float(weight[labels[a:j]=='WL_In10'].sum()),a,j,weight
def paths(name):
    d=OUT/name;me=cfg['cases'][name]
    log=(OUT/(name+'.log')).read_text(encoding='utf-8-sig')
    assert log.startswith("Exit code: 0") and 'DONE.' in log and 'nextnano++ 2.4.27' in log
    assert sha(d/(name+'.nnp'))==sha(IN/(name+'.nnp'))==me['sha256']
    assert (d/'copy_complete.txt').is_file()
    actual={k:verify(d,k,v,T) for k,v in me['materials'].items()}
    mat=me['materials']
    charge=(d/'bias_00000/total_charges.txt').read_text().splitlines()[:2]
    cen,names,ec,ev=R.device(d)
    (x,y,z),(phi,)=R.field(d/'bias_00000/potential.fld')
    X,Y,Z=cen
    iy=np.argmin(abs(Y));center=np.argmin(abs(X))
    assert all(t.shape==ec.shape for t in [ev,names,mean8(phi)])
    q=d/'bias_00000/Quantum/active'
    ref={};data={}
    for car,kind,sign,energy in [('h','kp6',-1,-ev),('e','Gamma',1,ec)]:
        es=R.table(q/kind/'energy_spectrum_k00000.dat')[:,1]
        assert len(es)==2
        E0=sign*es[0]
        axes,vol,mask,prob,_=R.get_state(q/kind,1,g)
        # Only the top valence eigenstate is used. The second returned level
        # is not necessarily its Kramers partner in this two-value extraction.
        cells=lib['material_grid'](axes,cen,names)
        wt=mean8(prob)*np.diff(axes[2])[:,None,None]*np.diff(axes[1])[None,:,None]*np.diff(axes[0])[None,None,:]
        assert abs(wt.sum()-1)<1e-6
        ref[car]=dict(E0=E0,states=es.tolist(),fraction={k:wt[cells==k].sum()/wt.sum() for k in mat})
        for s in scales:
            # Only compare the WL branch off the exact native field. Frozen strain and classical charge.
            V=energy+sign*(1-s/.4)*mean8(phi)
            dist=np.flatnonzero(X>g['D_nm']/2)
            ms=np.array([mat[n]['me_parallel'] if car=='e' else -1/(mat[n]['A1']+mat[n]['A3']) for n in names[:,iy,-1]])
            assert np.all(ms>0)
            for window in ([(3.5,3.5),(2.5,2.5),(3.5,5.5)] if s==.4 else [(3.5,3.5)]):
                lateral=[]
                for i in dist:
                    assert np.array_equal(names[:,iy,i],names[:,iy,-1])
                    local,wl,a,j,wgt=lowest(z,V[:,iy,i],ms,names[:,iy,i],window)
                    lateral.append((X[i],local,wl))
                for sample in ([15.7,19.5,22.5] if window==(3.5,3.5) and s==.4 else [19.5]):
                    i=dist[np.argmin(abs(X[dist]-sample))]
                    U,wl,a,j,weights=lowest(z,V[:,iy,i],ms,names[:,iy,i],window)
                    Umax=max(u for x0,u,_ in lateral if x0<=X[i])
                    for reach in ([.7,1.5,2.] if window==(3.5,3.5) and s==.4 and sample==19.5 else [1.5]):
                        def branch(col,E,up,down):
                            result={}
                            for sign0,ok in [('up',(Z>up)&(Z<=up+reach)),('down',(Z<down)&(Z>=p-reach))]:
                                idx=np.flatnonzero(ok)
                                assert len(idx)>0 and names[idx[-1] if sign0=='up' else idx[0],iy,col]=='GaN'
                                ii=int(idx[np.argmax(V[idx,iy,col])])
                                result[sign0]=dict(range=[int(idx[0]),int(idx[-1])],peak=ii,
                                         barrier=max(0.,V[ii,iy,col]-E),raw=V[ii,iy,col]-E)
                            return result
                        W=branch(i,U,b,w)
                        rec=dict(s=s,carrier=car,window=window,reach=reach,x_ref=sample,x=X[i],y=Y[iy],
                             W=W,wl=wl,U=U,Umax=Umax,lateral=lateral,range_z=[a,j],cell_weight=weights.tolist(),
                             profile=V[:,iy,i].tolist(),center_profile=V[:,iy,center].tolist(),WQ=max(0.,Umax-U))
                        # QD path includes the central WL under the footprint in the downward direction.
                        if s==.4:
                            rec.update(Q=branch(center,E0,top,b),QW=max(0.,Umax-E0),E0=E0)
                        k=car+'_'+str(len(data))
                        data[k]=rec
                        if reach==1.5 and sample==19.5 and window==(3.5,3.5):
                            print(name,car,round(s,4),round(wl,3),*[round(1e3*v,2) for v in
                                 [W['up']['raw'],W['down']['raw'],rec['WQ']]+([rec['QW'],rec['Q']['up']['raw'],rec['Q']['down']['raw']] if s==.4 else [])])
    return dict(verified_db=actual,charge=charge,levels=ref,z_nodes=z.tolist(),z_cells=Z.tolist(),scans=list(data.values()))
def pick(case,car,s=.4,x=19.5,reach=1.5,window=(3.5,3.5)):
    r,=[i for i in case['scans'] if i['carrier']==car and i['s']==s and i['reach']==reach and i['x_ref']==x and tuple(i['window'])==window]
    return r
def main():
    assert sha(IN/'params_snapshot.csv')==cfg['params_sha256']
    mats={k:v for c in cfg['cases'].values() for k,v in c['materials'].items()}
    for k,v in mats.items():verify(OUT/'bulk',k,v,T)
    obs0=json.loads(obs.read_text())['measured']
    for k,data in obs0.items():
        assert sha(root/data['file'])==data['sha256']
        ii=np.array(data['integrated_intensity_au'])
        np.testing.assert_allclose(ii/data['baseline_50K_au']*100,data['relative_percent_at_50K'])
    result=dict(temperature_K=T,sources={str(k.relative_to(root)):sha(k) for k in [IN/'variants.json',Path(__file__),obs,previous/'condition.json',previous/'states.py',previous/'transport.py',Path(R.__file__)]},
        measured=obs0,scales=scales,interfaces_nm=dict(lower=p,wl=w,base=b,apex=top),cases={})
    for name in cfg['cases']:
        result['cases'][name]=paths(name)
    (OUT/'profiles.json').write_text(json.dumps(result,ensure_ascii=False,allow_nan=False,indent=1)+'\n')
if __name__=='__main__':main()
