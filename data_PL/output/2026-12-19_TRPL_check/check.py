"""Descriptive TRPL checks. No physical rate-model fitting."""
from pathlib import Path
import hashlib,json
import numpy as np
from tlab_analysis import trpl
out=Path(__file__).resolve().parent
root=out.parents[2]
old=out.parent/'2026-12-18_escape_joint'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
manifest=old/'decay.json'
D=json.loads(manifest.read_text())['data']
data={}; points={}
rng=np.random.default_rng(154219)
B=300
bands={'1537':480,'1541':505,'1542':490}
def blocks(t):
    n=t.size;k=round(10/np.median(np.diff(t)))
    starts=rng.integers(n,size=(B,int(np.ceil(n/k))))
    return ((starts[:,:,None]+np.arange(k))%n).reshape(B,-1)[:,:n]
def basis(x,grid):
    e=np.r_[x[0]-(x[1]-x[0])/2,(x[1:]+x[:-1])/2,x[-1]+(x[-1]-x[-2])/2]
    u=grid[:,None]
    return np.exp(-e[:-1]/u)*(-np.expm1(-np.diff(e)/u))*u/np.diff(e)
def single(t,y,lo=10,hi=250,ix=None):
    x=(t>=lo)&(t<=hi)
    grid=np.geomspace(3,1000,1301)
    m=basis(t[x],grid);b=m-m.mean(1,keepdims=True)
    lens=np.linalg.norm(b,axis=1);b/=lens[:,None]
    Y=y[:,x];v=(Y-Y.mean(1,keepdims=True))@b.T
    best=v.argmax(1);amp=np.maximum(0,v.max(1))/lens[best]
    C=Y.mean(1)-amp*m[best].mean(1)
    fit=amp[:,None]*m[best]+C[:,None];res=Y-fit
    a=dict(tau=grid[best],amp=amp,C=C,RMS=np.mean(res**2,1)**.5)
    if ix is not None:
        bs=[]
        for j in range(len(y)):
            z=fit[j]+res[j][ix]
            bs.append(grid[((z-z.mean(1,keepdims=True))@b.T).argmax(1)])
        a.update(interval=np.percentile(bs,[2.5,97.5],axis=1).T,red_minus_blue=np.percentile(bs[-1]-bs[0],[2.5,97.5]))
        return a,fit,np.array(bs)
    return a
def double(t,y,lo=0,hi=250,boot=False):
    sel=(t>=lo)&(t<=hi);x=t[sel];Y=y[sel]
    grid=np.geomspace(1,500,111);m=basis(x,grid)
    a=m-m.mean(1,keepdims=True);lens=np.linalg.norm(a,axis=1);a/=lens[:,None]
    i,j=np.where((grid[:,None]<grid[None,:]) & (grid[:,None]<=100)&(grid[None,:]>=5))
    corr=(a@a.T)[i,j];denom=1-corr**2
    def solve(z):
        p=(z-z.mean(1,keepdims=True))@a.T
        l=p[:,i];r=p[:,j]
        f=(l-corr*r)/denom;s=(r-corr*l)/denom
        merit=np.where((f>0)&(s>0),f*l+s*r,-np.inf)
        row=np.arange(len(z));win=merit.argmax(1)
        ok=merit[row,win]>np.maximum(p.max(1),0)**2+1e-7
        idx=np.array([i[win],j[win]]).T
        amps=np.stack([f[row,win],s[row,win]],1)/lens[idx]
        idx[~ok]=p[~ok].argmax(1)[:,None]
        amps[~ok,0]=np.maximum(0,p[~ok].max(1))/lens[idx[~ok,0]]
        amps[~ok,1]=0.
        tau=grid[idx]
        area=amps*tau*(-np.expm1(-250/tau))
        return np.c_[tau,amps,area]
    val=solve(Y[None,:])[0];tau,amp=val[:2],val[2:4]
    parts=amp[:,None]*basis(x,tau);c=Y.mean()-parts.sum(0).mean()
    fit=parts.sum(0)+c;res=Y-fit
    d=dict(val=val,C=c,RMS=np.mean(res**2)**.5,R2=1-np.sum(res**2)/np.sum((Y-Y.mean())**2))
    if not boot:return d
    ix=blocks(x)
    bs=np.concatenate([solve(fit+res[q]) for q in np.array_split(ix,6)])
    stable=(bs[:,0]>1.01)&(bs[:,1]<499)&(bs[:,1]>2*bs[:,0])&(bs[:,5]>0)&(bs[:,4]>0)
    d.update(interval=np.percentile(bs,[2.5,97.5],axis=0),resolved_fraction=np.mean(stable))
    return d,parts,bs
def slope(t,values,lo,hi):
    pick=(t>=lo)&(t<=hi);u=values[pick];x=t[pick]
    if np.any(u<=0):return None
    y=np.log(u[:,1]/u[:,0])
    def diff(x,y):return 100*np.polyfit(x,y,1)[0]
    v=[diff(np.delete(x,i),np.delete(y,i)) for i in range(len(x))]
    return [diff(x,y),min(v),max(v)]
def analyze(sample,mo):
    records=sorted((q for q in D if q['sample']==sample and q['series']==mo),key=lambda q:q['T'])
    rows=[];key=sample+'/'+mo;T=np.array([v['T'] for v in records])
    first=bands[sample];edges=np.arange(first,first+61,20);is1=mo=='May'
    for rec in records:
        p=root/rec['file'];assert sha(p)==rec['sha256']
        f=trpl.read_file(p);raw=f.to_streak_image()
        time=np.sort(f.time.unique())*(1000 if is1 else 1);wave=np.sort(f.wavelength.unique())*4
        v=raw.sum(1);t=time-time[v.argmax()];assert abs(time[v.argmax()]-rec['peak'])<1.e-7
        ref=(time>=950)&(time<=990) if is1 else (t>=-80)&(t<=-20)
        end=(t>=250)&(t<=280);pre=(t>=-80)&(t<=-20)
        assert np.all([sel.any() for sel in [ref,end,pre]])
        scalar=v[ref].mean()/640
        clean=raw-scalar;V=clean.sum(1)
        masks=np.array([(wave>=a)&(wave<b) for a,b in zip(edges[:-1],edges[1:])])
        y=masks.astype(float)@clean.T
        common=(t>=10)&(t<=250);two=(t>=0)&(t<=250)
        single_fit,F,sb=single(t,y,ix=blocks(t[common]))
        double_fit,P,db=double(t,V,boot=True)
        gates=np.array([(t>=0)&(t<20),(t>=20)&(t<=200),(t>=80)&(t<=200),(t>=5)&(t<25)])
        def sums(bg):return np.array([(v[z]-bg).sum() for z in gates])
        tag=rec['tag']
        row=dict(T=rec['T'],file=rec['file'],sha256=rec['sha256'],tag=tag,
          t0=rec['peak'],mean_V=v[ref].mean(),scalar=scalar,nref=ref.sum(),pixels=masks.sum(1),max_pixel=raw.max(),
          gate_counts=gates.sum(1),area=sums(v[ref].mean()),area_tail=sums(v[end].mean()),area_pre=sums(v[pre].mean()),
          bands=single_fit,bands5=single(t,y,5),bands20=single(t,y,20),
          extended=single(t,y,10,400) if is1 else None,
          bi=double_fit,bi5=double(t,V,5),bi200=double(t,V,0,200),
          bi400=double(t,V,0,400) if is1 else None)
        if sample=='1541':
            ys=np.stack([y[0],clean[:,(wave>=545)&(wave<=575)].sum(1)])
            row['prior_window']=single(t,ys,10,400 if is1 else 250)
        for k,arr in dict(time=time,t=t,wave=wave,v=v,V=V,ref=ref,pre=pre,end=end,masks=masks,y=y,common=common,
             two=two,gates=gates,band_fit=F,band_bs=sb,parts=P,bi_bs=db,spec=clean[common].sum(0)).items():
            points[tag+'/'+k]=arr
        rows.append(row)
    ref50=key+'/50/band_bs'
    for row in rows:
        t=row['T'];rr=rows[list(T).index(50)]
        sb=points[row['tag']+'/band_bs']
        rate=1000/row['bands']['tau']-1000/rr['bands']['tau']
        b=1000/sb-1000/points[ref50]
        row.update(dk=rate,dk_interval=np.percentile(b,[2.5,97.5],axis=1).T,
          dk_RB=np.percentile(b[-1]-b[0],[2.5,97.5]))
    a=lambda k:np.array([x[k] for x in rows])
    bi=lambda k:np.array([x[k]['val'] for x in rows])
    contrasts={'gates':a('area')[:,:2],'late':a('area')[:,[0,2]],'tail':a('area_tail')[:,:2],
        'pre':a('area_pre')[:,:2],'bi':bi('bi')[:,4:],'bi5':bi('bi5')[:,4:],'bi200':bi('bi200')[:,4:],
        'amp':bi('bi')[:,2:4]}
    if is1:contrasts['bi400']=bi('bi400')[:,4:]
    slopes={str(lo)+'-'+str(hi):{k:slope(T,v,lo,hi) for k,v in contrasts.items()} for lo,hi in [(50,200),(100,200),(50,250),(50,300),(150,250),(T.min(),300)]}
    mid=(T>=100)&(T<=200);x=T[mid]
    assert list(x)==[100,125,150,175,200]
    weights=(x-x.mean())*100/np.sum((x-x.mean())**2)
    outcomes={}
    for name,v in contrasts.items():
        u=v[mid]
        if np.all(u>0):
            outcomes[name]=dict(slopes=weights@np.log(u),percent=100*u/u[0])
    zs=np.array([points[row['tag']+'/bi_bs'][:,4:] for row in rows if 100<=row['T']<=200])
    valid=(zs>0).all(axis=(0,2))
    dif=weights@np.log(zs[:,valid,1]/zs[:,valid,0])
    outcomes['bi'].update(diff_interval=np.percentile(dif,[2.5,97.5]),n=len(dif))
    points[key+'/delta_boot']=dif
    data[key]=dict(rows=rows,edges=edges,slopes=slopes,middle=outcomes)
    print(key,'done',flush=True)
if __name__=='__main__':
    for s in bands:
        for mo in ('May','July'):analyze(s,mo)
    np.savez_compressed(out/'points.npz',**points)
    (out/'checks.json').write_text(json.dumps(dict(input=sha(manifest),code=sha(Path(__file__)),seed=154219,series=data),
      ensure_ascii=False,indent=1,allow_nan=False,default=lambda x:x.tolist()))
