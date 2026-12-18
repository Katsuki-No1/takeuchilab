"""Common-window TRPL audit of the May and July series. No PL scaling across instruments."""
from pathlib import Path
import re, json, hashlib, sys
import numpy as np
from scipy.optimize import minimize_scalar
from tlab_analysis import trpl
OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[2]
BASE=ROOT/'data_PL/2026'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,d):
    p.write_text(json.dumps(d,ensure_ascii=False,allow_nan=False,indent=1,default=lambda x:x.tolist() if hasattr(x,"tolist") else str(x))+'\n')
def solve(t,y,lo,hi,rng=None):
    ind=(t>=lo)&(t<=hi)
    x=t[ind];Y=y[ind];assert x.size>80 and x[-1]>hi-3
    # Evaluate the exponential exactly averaged over acquisition bins.
    edge=np.r_[x[0]-(x[1]-x[0])/2,(x[:-1]+x[1:])/2,x[-1]+(x[-1]-x[-2])/2]
    def fun(tau):
        return np.exp(-(edge[:-1]-edge[0])/tau)*(-np.expm1(-np.diff(edge)/tau))*tau/np.diff(edge)
    def evalfit(u,full=False):
        phi=fun(np.exp(u));basis=phi-phi.mean();a=max(0.,basis@(Y-Y.mean())/(basis@basis))
        c=Y.mean()-a*phi.mean(); fit=c+a*phi
        if full:return a,c,fit
        return np.sum((fit-Y)**2)
    res=minimize_scalar(evalfit,bounds=np.log([3.,3000.]),method='bounded',options=dict(xatol=1e-8))
    a,c,fit=evalfit(res.x,True);err=Y-fit;rmse=np.sqrt(np.mean(err**2))
    assert res.success
    record=dict(tau=np.exp(res.x),a=a,c=c,rmse=rmse,contrast=a/rmse,
        window=[lo,hi],n=len(Y),origin=edge[0],fit=fit,interval=None)
    if rng is not None:
        k=round(10/np.median(np.diff(x)))
        pos=rng.integers(len(err),size=(400,int(np.ceil(len(err)/k))))
        indices=(pos[:,:,None]+np.arange(k))%len(err)
        boot=fit+err[indices.reshape(400,-1)[:,:len(err)]]
        grid=np.geomspace(3,3000,1001)
        M=fun(grid[:,None]);M-=M.mean(1,keepdims=True);M/=np.linalg.norm(M,axis=1,keepdims=True)
        scores=(boot-boot.mean(1,keepdims=True))@M.T
        taus=grid[np.maximum(scores,0).argmax(1)]
        record.update(interval=np.percentile(taus,[2.5,97.5]),block=k,boot=taus)
    return record
def files():
    may=[f for f in (BASE/"学会で使用するdata").rglob("*.img") if "温度" in str(f) and re.match("^(1537|1541|1542)_[0-9]+K_",f.name)]
    july=[f for d in BASE.glob("*07*") for f in d.rglob("*.img") if ("温度" in str(f) or d.name.endswith('1542')) and re.match("^(1537|1541|1542)_[0-9]+K_",f.name)]
    assert len(may)==31 and len(july)==30,(len(may),len(july))
    for key,series in [('May',may),('July',july)]:
        for f in sorted(series):yield key,f
def main():
    rng=np.random.default_rng(154118)
    table=[];arr={}
    for series,path in files():
        sample,tk=path.name.split('_')[:2];T=int(tk[:-1]);tag=f'{sample}/{series}/{T}'
        d=trpl.read_file(path);raw=d.to_streak_image()
        may=series=='May'
        assert ('Time=1 us' if may else 'Time=500 ns') in d.metadata[1],path
        time=np.sort(d.time.unique())*(1000 if may else 1);wave=np.sort(d.wavelength.unique())*4
        assert raw.shape==(len(time),len(wave))==(480,640)
        v=raw.sum(axis=1); ip=int(v.argmax());peak=time[ip];t=time-peak
        ref=(time>=950)&(time<=990)
        assert ref.sum()==(20 if may else 0)
        val=v[ref].mean() if may else None; bg=val/len(wave) if may else 0.
        corrected=raw-bg
        band=(wave>=495)&(wave<=570); narrow=(wave>=505)&(wave<=570)
        assert band.any() and wave.min()<=495 and wave.max()>=570
        Y=corrected[:,band].sum(axis=1)
        assert abs(peak-(477 if may else 200))<25,(path,peak)
        rec=dict(tag=tag,sample=sample,series=series,T=T,file=str(path.relative_to(ROOT)),sha256=sha(path),
            header=d.metadata[:2],peak=peak,peak_index=ip,n_wave=len(wave),n_band=int(band.sum()),
            n_ref=int(ref.sum()),mean_v=val,scalar=bg if may else None)
        allfits={'common':solve(t,Y,10,250,rng),'early5':solve(t,Y,5,250),'late20':solve(t,Y,20,250),
             'full':solve(t,corrected.sum(1),10,250),'narrow':solve(t,corrected[:,narrow].sum(1),10,250),
             'short':solve(t,Y,10,200)}
        if may:allfits['long']=solve(t,Y,10,400)
        for k,r in allfits.items():
            arr[tag+'/'+k+'_fit']=r.pop('fit')
            if 'boot' in r:arr[tag+'/bootstrap_tau']=r.pop('boot')
        rec['fit']=allfits
        for k,vv in dict(time=time,wave=wave,v=v,ref=ref,t=t,band=band,narrow=narrow,Y=Y,
                  raw_band=raw[:,band].sum(1),Y_full=corrected.sum(1),Y_narrow=corrected[:,narrow].sum(1),
                  common=(t>=10)&(t<=250),spectral_sum=corrected[(t>=10)&(t<=250)].sum(0)).items():
            arr[tag+'/'+k]=vv
        table.append(rec)
        if sample=='1541':
            print(tag,*[round(a['tau'],2) for a in allfits.values()],np.round(allfits['common']['interval'],1),round(allfits['common']['contrast'],2),flush=True)
    assert len({r['tag'] for r in table})==len(table)
    write(OUT/'decay.json',dict(seed=154118,hash=sha(Path(__file__)),reader=str(trpl.__file__),data=table))
    np.savez_compressed(OUT/'traces.npz',**arr)
if __name__=='__main__':main()
