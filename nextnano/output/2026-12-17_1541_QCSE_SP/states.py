"""3D Galerkin Schrödinger-Poisson for photoexcited 1541. All lengths nm, energies eV."""
from pathlib import Path
import json,hashlib,sys,time
from runpy import run_path
import numpy as np
import scipy.linalg as la
from scipy.special import expit
from scipy.optimize import brentq
from scipy.interpolate import RegularGridInterpolator

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[2]
IN=ROOT/"nextnano/input"/OUT.name
spec=json.loads((IN/"variants.json").read_text())
g=spec["cases"]["polar"]["geometry"]
prev=run_path(str(OUT.parent/"2026-12-16_1541_CWPL_shape_In30_40/analyze.py"))
lib=prev["lib"]
R=lib["READER"]
sha=lib["sha"]
HC=1239.841984
KB=8.617333262e-5
EPS=9.9462487
wl0=g["pitch_nm"]+g["AlGaN_nm"]
base=wl0+g["WL_nm"]
apex=base+g["h_nm"]
D=g["D_nm"]
def audit(name):
    d=OUT/name
    info=spec["cases"][name]
    assert sha(IN/(name+".nnp"))==info["sha256"]==sha(d/(name+".nnp"))
    log=(OUT/(name+".log")).read_text(encoding="utf-8-sig")
    assert log.startswith("Exit code: 0") and "DONE." in log and "nextnano++ 2.4.27" in log and log.count("-direction:  periodic")==3
    assert (d/"copy_complete.txt").exists()
    assert "successfully" in (d/"job_done.txt").read_text().lower()
    mats={k:lib["LIB"]["verified_qd_values"](d,k,v,25) for k,v in info["materials"].items()}
    q=d/"bias_00000/Quantum/active"
    e,h=[R.table(q/k/"energy_spectrum_k00000.dat")[:,1] for k in ("Gamma","kp6")]
    transitions=R.table(q/"Gamma_kp6/transition_energies_k00000.txt")
    assert len(e)==8 and len(h)==16 and len(transitions)==128
    for i,j,v in transitions: assert abs(e[int(i)-1]-h[int(j)-1]-v)<7e-6
    return dict(e=e.tolist(),v=h.tolist(),materials=mats,
                charges=(d/"bias_00000/total_charges.txt").read_text().splitlines()[:2])
def potential(name):
    axes,(pot,)=R.field(OUT/name/"bias_00000/potential.fld")
    return axes,np.array(pot)
def solve_axis(x):
    delta=np.diff(x)
    d=.5*(delta+np.roll(delta,1))
    B=np.eye(len(d))-np.roll(np.eye(len(d)),1,axis=1)
    H=(B.T/delta)@B
    e,u=la.eigh(H,np.diag(d))
    assert abs(e[0])<1e-8 and e[1]>0
    e[0]=0.
    return e,u
def matrix_apply(M,x,axis):
    return np.moveaxis(np.tensordot(M,x,axes=([1],[axis])),0,axis)
def indices(x,t):
    j=np.argmin(abs(t[:,None]-x),axis=1)
    assert max(abs(t-x[j]))<1e-6
    return j
class Electro:
    """Periodic finite volume on full nonuniform mesh; neutral excess charge only."""
    def __init__(self,xyz,axes):
        x,y,z=xyz
        qx,qy,qz=axes
        self.take=np.ix_(indices(z,qz),indices(y,qy),indices(x,qx))
        self.xy=np.ix_(np.arange(len(z)-1),indices(y,qy),indices(x,qx))
        (ez,uz),(ey,uy),(ex,ux)=[solve_axis(x) for x in xyz[::-1]]
        self.u=[uz,uy,ux]
        eig=ez[:,None,None]+ey[None,:,None]+ex[None,None,:]
        eig[0,0,0]=np.inf
        self.kernel=4*np.pi*1.43996455/eig
        self.Z=np.zeros((len(z)-1,len(qz)))
        for n in (-1,0,1):
            tt=qz+n*g["pitch_nm"]
            ix=np.searchsorted(z,tt,side="right")-1
            assert min(ix)>=0 and max(ix)+1<len(z)-1
            a=(tt-z[ix])/(z[ix+1]-z[ix])
            self.Z[ix,np.arange(len(tt))]+=1-a
            self.Z[ix+1,np.arange(len(tt))]+=a
        assert np.max(abs(self.Z.sum(0)-3))<1e-10
    def calc(self,charge,eps):
        b=np.zeros_like(self.kernel)
        b[self.xy]=matrix_apply(self.Z,charge,0)
        assert abs(b.sum())<1e-7
        for i,u in enumerate(self.u):b=matrix_apply(u.T,b,i)
        b*=self.kernel/eps
        for i,u in enumerate(self.u):b=matrix_apply(u,b,i)
        return np.pad(b,[(0,1)]*3,mode='wrap')

class Basis:
    def __init__(self,dev,kind,nb):
        self.elec=kind=="Gamma"
        self.spin=2 if self.elec else 1
        self.sign=1 if self.elec else -1
        s=dev.shape
        comps=[None] if self.elec else ["x1","x2","y1","y2","z1","z2"]
        m=len(comps)
        A=np.empty((2*nb,m,np.prod(s)),complex)
        E=[]
        for i,name in enumerate(["polar","flat"]):
            folder=OUT/name/"bias_00000/Quantum/active"/kind
            E.extend(dev.native[name]["e" if self.elec else "v"][:nb])
            for j in range(nb):
                for l,lab in enumerate(comps):
                    ax,p=R.amplitude(folder,j+1,lab)
                    for f,k in zip(dev.axes,ax):assert np.allclose(f,k)
                    A[i*nb+j,l]=p.ravel()
        A*=np.sqrt(dev.vol.ravel())
        F=A.reshape(2*nb,-1)
        S=F.conj()@F.T
        for sl in [slice(0,nb),slice(nb,None)]:
            assert np.max(abs(S[sl,sl]-np.eye(nb)))<1e-5
        # H_polar acting on flat eigenstates gives E_flat - (phi_polar - phi_flat).
        V=np.tile(dev.dv.ravel(),m)
        H=S*np.array(E)
        H[:,nb:]-=F.conj()@(F[nb:]*V).T
        self.skew=float(np.max(abs(H-H.conj().T)))
        print(kind,"basis hermiticity mismatch eV",self.skew)
        H=(H+H.conj().T)/2
        w,u=la.eigh(S)
        use=w>1e-6
        self.X=u[:,use]/np.sqrt(w[use])
        self.H=self.sign*(self.X.conj().T@H@self.X)
        self.n=len(self.H)
        self.raw=A
        # Density matrix contractions, compressed over the in-plane square symmetries.
        ngrp=dev.mult.size
        self.B=np.zeros((ngrp,self.n,self.n),complex)
        order=dev.order
        for l in range(m):
            T=A[:,l].T@self.X
            t=T[order]
            for j in range(self.n):
                self.B[:,j]+=np.add.reduceat(t[:,j:j+1].conj()*t,dev.start,axis=0)
        self.B=self.B.reshape(ngrp,-1)
        assert np.max(abs(self.B.sum(axis=0).reshape(self.n,self.n)-np.eye(self.n)))<1e-6
        self.trunc=[*range(nb//2),*range(nb,nb+nb//2)]
        self.U=la.orth((self.X.conj().T@S)[:,self.trunc])
    def bound(self,field,N,reduced=False):
        H=self.H-self.sign*(field@self.B).reshape(self.n,self.n)
        if reduced:
            e,c=la.eigh(self.U.conj().T@H@self.U)
            c=self.U@c
        else:e,c=la.eigh(H)
        def fd(mu):return self.spin*expit((mu-e)/(KB*25))
        if N>0:
            mu=brentq(lambda m:fd(m).sum()-N,e[0]-2,e[-1]+2,xtol=1e-14)
            occ=fd(mu)
        else:occ=np.zeros_like(e);mu=None
        pop=(c.conj()*occ)@c.T
        charge=(self.B@pop.ravel()).real
        return e,c,occ,charge,mu
    def states(self,c):
        return np.einsum('ij,ikp->jkp',self.X@c,self.raw,optimize=True)
class Device:
    def __init__(self):
        self.native={name:audit(name) for name in ("polar","flat")}
        self.xyz,self.bare=potential("polar")
        xyz,f=potential("flat")
        for a,b in zip(self.xyz,xyz):np.testing.assert_allclose(a,b)
        self.flat=f
        d=OUT/"polar"
        self.cent,self.names,self.ec,self.ev=R.device(d)
        self.axes,self.vol,self.mask,_,_=R.get_state(d/"bias_00000/Quantum/active/Gamma",1,g)
        self.shape=self.vol.shape
        self.cells=lib["material_grid"](self.axes,self.cent,self.names)
        self.solver=Electro(self.xyz,self.axes)
        self.dv=(self.bare-self.flat)[self.solver.take]
        self.scale=np.ptp(self.bare)
        self.offset=indices(self.xyz[2],np.array([base,apex]))
        self.drop=self.dropof(self.bare)
        print("polar, flat voltage",self.drop,self.dropof(self.flat),"V")
        assert np.ptp(f)<1e-4
        x,y,z=self.axes
        assert np.allclose(x,y) and np.allclose(x,-x[::-1])
        iz,iy,ix=np.indices(self.shape)
        i,j=abs(ix-len(x)//2),abs(iy-len(y)//2)
        ids=iz*len(x)**2+np.maximum(i,j)*len(x)+np.minimum(i,j)
        _,self.ind,self.mult=np.unique(ids.ravel(),return_inverse=True,return_counts=True)
        self.order=np.argsort(self.ind)
        self.start=np.r_[0,np.cumsum(self.mult)[:-1]]
        self.e=Basis(self,"Gamma",8)
        self.h=Basis(self,"kp6",16)
        print("endpoint reproduction")
        for field,name in [(0*self.dv,"polar"),(-self.dv,"flat")]:
            ee=self.e.bound(self.group(field),0)[0]
            hh=self.h.bound(self.group(field),0)[0]
            errs=[ee[0]-self.native[name]["e"][0],hh[0]+self.native[name]["v"][0]]
            print(name,errs)
            self.native[name]["reproduction_meV"]=(np.array(errs)*1e3).tolist()
            assert max(abs(np.array(errs)))<.003
    def dropof(self,v):
        c=v[:,v.shape[1]//2,v.shape[2]//2]
        return float(c[self.offset[1]]-c[self.offset[0]])
    def group(self,phi):
        return np.bincount(self.ind,phi.ravel())/self.mult
    def ungroup(self,rho):
        return (rho/self.mult)[self.ind].reshape(self.shape)
    def sc(self,N,eps=EPS,reduced=False,flat=False,guess=None):
        # phi is the excess potential in V, positive for net hole charge.
        x=self.group(-self.dv) if flat else (np.zeros(len(self.mult)) if guess is None else guess.copy())
        hist=[];fs=[];xs=[]
        for it in range(160):
            e=self.e.bound(x,N,reduced)
            h=self.h.bound(x,N,reduced)
            q=self.ungroup(h[3]-e[3])
            corr=(self.flat-self.bare) if flat else self.solver.calc(q,eps)
            y=self.group(corr[self.solver.take])
            r=y-x
            hist.append([float(np.max(abs(r))),float(e[0][0]+h[0][0]),float(self.dropof(corr)+self.drop)])
            if hist[-1][0]<2e-7:break
            fs.append(r);xs.append(x)
            if len(fs)>8:fs.pop(0);xs.pop(0)
            dx=np.diff(xs,axis=0).T;df=np.diff(fs,axis=0).T
            alpha=.35
            x=x+alpha*r-(dx+alpha*df)@np.linalg.lstsq(df,r,rcond=1e-7)[0]
        else:raise RuntimeError(("SC",N,hist[-4:]))
        return x,e,h,corr,hist
    def results(self,N,label,arrays,eps=EPS,reduced=False,flat=False,guess=None,detailed=True):
        x,e,h,corr,hist=self.sc(N,eps,reduced,flat,guess)
        rec=dict(label=label,N=N,eps=eps,reduced=reduced,flat=flat,history=hist,
                 V_drop=self.dropof(self.bare+corr),raw_gap_eV=e[0][0]+h[0][0],
                 ee=e[0].tolist(),ev=(-h[0]).tolist(),occ_e=e[2].tolist(),occ_h=h[2].tolist(),
                 mu_e=e[4],mu_h=(-h[4] if N else None))
        save={}
        psi=self.e.states(e[1][:,:1])[0,0]
        v=self.h.states(h[1][:,:2])
        pe=(abs(psi)**2).reshape(self.shape)/self.vol
        ph=(abs(v)**2).sum(axis=1).mean(axis=0).reshape(self.shape)/self.vol
        for carrier,density in [("e1",pe),("h1",ph)]:
            rec[carrier]=lib["integrate"](density,self.axes,self.cells,"QD_In30",D/2,save,carrier)
        rec["separation_nm"]=rec["e1"]["zmean_nm"]-rec["h1"]["zmean_nm"]
        rec["screen_drop"]=1-rec["V_drop"]/self.drop
        rec["overlap_abs"]=float((np.sqrt(pe*ph)*self.vol).sum())
        coeff=R.p_coefficients(g)[1][self.mask.ravel(),1]
        rec["inplane_M2"]=float((abs(v[:,:4,:]@(psi.conj()*coeff))**2).sum()/4)
        for key,u in [("e",e),("h",h)]:
            rec["charge_"+key]=float(u[3].sum())
            if N:
                density=self.ungroup(u[3])/(N*self.vol)
                rec["all_"+key]=lib["integrate"](density,self.axes,self.cells,"QD_In30",D/2,save,"all_"+key)
        rec["J_eV"]=prev["interaction"](self.axes,pe,ph,EPS,.22 if detailed else .48)
        rec["photon_eV"]=rec["raw_gap_eV"]-rec["J_eV"]
        rec["nm"]=HC/rec["photon_eV"]
        if detailed:
            rec["coarse_eV"]=prev["interaction"](self.axes,pe,ph,EPS,.48)
            save["correction"]=corr
            arrays.update({label+"/"+k:v for k,v in save.items()})
        print(label,round(N,6),len(hist),*[round(float(k),6) for k in (rec["V_drop"],rec["raw_gap_eV"],rec["J_eV"],rec["nm"],rec["h1"]["fraction"]["QD"],rec["separation_nm"],rec["inplane_M2"])],flush=True)
        return rec,x
def main():
    assert sha(IN/"params_snapshot.csv")==spec["params_sha256"]
    target=lib["cwpl"]()
    dev=Device()
    arrays=dict(x=dev.axes[0],y=dev.axes[1],z=dev.axes[2],cell_y0=dev.cells[:,len(dev.axes[1])//2-1,:])
    results={}
    cache={}
    def calc(n):
        if n not in cache:
            init=cache[min(cache,key=lambda k:abs(k-n))][1] if cache else None
            cache[n]=dev.results(n,"scan",arrays,detailed=False,guess=init)
        return cache[n][0]["photon_eV"]
    def publish():
        report=dict(native=dev.native,cwpl=target,targets=spec["targets_eV"],summary=results,
             skew=[dev.e.skew,dev.h.skew],scan=[k[0] for n,k in sorted(cache.items())],
             metadata=dict(temperature_K=25,epsilon=EPS,occupation="two quasi-Fermi levels",geometry=g),
             hashes={str(f.relative_to(ROOT)):sha(f) for f in [IN/"variants.json",Path(__file__),Path(R.__file__),prev["source"],OUT.parent/"2026-12-16_1541_CWPL_shape_In30_40/analyze.py",OUT/"bulk_verified.json"]})
        (OUT/"states.json").write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False)+"\n")
        np.savez_compressed(OUT/"fields.npz",**arrays)
    for key in ("dark","flat"):
        results[key],_=dev.results(0,key,arrays,flat=key=="flat")
    publish()
    for n in (0.,.5,1.,2.,3.,4.,6.,8.):
        calc(n)
    publish()
    # Coarse optical postprocessing for the search only, then evaluate the fine quadrature.
    for key,nm in [("low",520),("cw",514.8),("high",507)]:
        t=HC/nm
        xx=np.arange(0,8.1,.5).tolist()
        avail=sorted(cache)
        pair=next(((a,b) for a,b in zip(avail,avail[1:]) if calc(a)<=t<=calc(b)),None)
        if pair is None:
            print("unreachable in scan",key);continue
        n=brentq(lambda n:calc(n)-t,*pair,xtol=.0005)
        init=cache[min(cache,key=lambda k:abs(k-n))][1]
        r,x=dev.results(n,key,arrays,guess=init)
        r["target_nm"]=nm
        results[key]=r
        if key=="cw":
            for label,args in [("reduced",dict(reduced=True)),("eps9",dict(eps=9.28)),("eps11",dict(eps=11.0))]:
                results[label],_=dev.results(n,label,arrays,guess=x,detailed=False,**args)
        publish()
    print("FINISHED")
if __name__=="__main__": main()
