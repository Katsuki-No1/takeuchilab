"""Compare frozen 300 K escape paths against common CWPL temperatures, and optionally infer rate bounds."""
from pathlib import Path
import json,itertools
import numpy as np
from scipy.optimize import least_squares,minimize_scalar
from decay import OUT,ROOT,sha,write
prior=ROOT/"nextnano/output/2026-12-18_1541_Al_loss"
d=json.loads((prior/'profiles.json').read_text())
base=json.loads((prior/'branching.json').read_text())
assert sha(prior/'profiles.json')==base['profiles_sha']
temps=np.arange(50,301,25,dtype=float)
kb=8.617333262e-5
samples=['1537','1541','1542']
def loss(name,T,r=1,q=1,alpha=1,eta_e=1):
    def f(E):return np.exp(-E/(kb*T))
    out=[]
    for car in ['h','e']:
        j,=[u for u in d['cases'][name]['scans'] if u['s']==.4 and u['carrier']==car and u['window']==[3.5,3.5] and u['reach']==1.5 and u['x_ref']==19.5]
        w,qdir=[q*sum(f(j[k][side]['barrier']) for side in ('up','down')) for k in ('W','Q')]
        cap=f(j['WQ'])/r
        out.append((eta_e if car=='e' else 1.)*(alpha*qdir+f(j['QW'])*w/(cap+w)))
    return np.sum(out,axis=0)
def norm(A):return (1+A[0])/(1+A)
def err(y,m):return 100*(m/y-1)
def rmse(e):return np.sqrt(np.mean(np.square(e)))
def prefix(e):
    def end(th):
        z=np.flatnonzero(abs(e)>th)
        return int(temps[z[0]-1]) if len(z) else 300
    return {str(x):end(x) for x in (10,20,25,30)}
def fit(lam,y,where,which,held_rho=None):
    def pred(x):
        A=np.zeros_like(y)
        if which in ('thermal','both'):A+=lam*(held_rho if held_rho is not None else np.exp(x[0]))
        if which in ('effective','both'):A+=np.exp(x[-2]-x[-1]*.001/(kb*temps))
        return norm(A)
    def fun(x):return np.log(pred(x)[where]/y[where])
    if which=='thermal':
        sol=minimize_scalar(lambda x:np.sum(fun([x])**2),bounds=(-40,80),method='bounded')
        x=np.array([sol.x])
    else:
        free=(which=='both' and held_rho is None)
        choices=[]
        for e in (15,55,100,250):
            init=([17.] if free else [])+[np.log(40)+e/25,e]
            choices.append(least_squares(fun,init,bounds=(([-40] if free else [])+[-40,0.1],([80] if free else [])+[70,600]),x_scale='jac',max_nfev=600))
        sol=min(choices,key=lambda v:v.cost);x=sol.x
    assert sol.success
    values=pred(x)
    return dict(rho=(np.exp(x[0]) if held_rho is None else held_rho) if which!='effective' else 0.,
                Q=np.exp(x[-2]) if which!='thermal' else 0.,Ea_meV=x[-1] if which!='thermal' else None,
                predicted=values,train_log_rmse=rmse(fun(x)),train_rmse_percent=rmse(err(y[where],values[where])))
def main():
    dec=json.loads((OUT/'decay.json').read_text());z=np.load(OUT/'traces.npz')
    assert dec['hash']==sha(OUT/'decay.py')
    ref={'sha':{str(f.relative_to(ROOT)):sha(f) for f in [Path(__file__),prior/'profiles.json',prior/'branching.json',OUT/'decay.json',OUT/'traces.npz']},
         'T':temps,'samples':{}}
    for ix,sample in enumerate(samples):
        name=['Al00','Al10','Al20'][ix];me=d['measured'][sample]
        assert sha(ROOT/me['file'])==me['sha256']
        np.testing.assert_array_equal(me['temperature_K'][1:],temps)
        a=np.array(me['integrated_intensity_au'])[1:];y=a/a[0]
        l=loss(name,temps)
        np.testing.assert_allclose(l[-1],base['results'][name]['standard']['total'],atol=0,rtol=1e-12)
        assert np.all(l>0)
        old=norm(l*base['escape_only_consistency']['Al00']['required_rho'])
        np.testing.assert_allclose(old[-1],base['escape_only_consistency'][name]['if_1537_reference'])
        out=dict(measurement=me,al=name,U=y,lambda_T=l,legacy=old,legacy_error=err(y,old),legacy_prefix=prefix(err(y,old)),fit={},joint={})
        ref['samples'][sample]=out
        train=(temps>50)&(temps<300)
        print(sample,'observed',np.round(100*y,2),'legacy',np.round(100*old,2),'prefix',out['legacy_prefix'])
        for method in ['thermal','effective','both']:
            best=fit(l,y,train,method)
            loo=np.ones_like(y);fits=[]
            for i,t in enumerate(temps[1:],1):
                tempfit=fit(l,y,train&(temps!=t),method)
                loo[i]=tempfit['predicted'][i]
                if t!=300:fits.append(tempfit)
            best.update(loo=loo,errors=err(y,loo),prefix=prefix(err(y,loo)),loo_rmse_percent=rmse(err(y,loo)[train]),
                 loo_log_rmse=rmse(np.log(loo[train]/y[train])),omit_one_range=[np.min([v['predicted'] for v in fits],axis=0),np.max([v['predicted'] for v in fits],axis=0)],
                 omit_one_Ea_meV=[f['Ea_meV'] for f in fits],folds=fits)
            best['cutoff_fits']={str(end):fit(l,y,(temps>50)&(temps<=end),method) for end in [200,250,300]}
            out['fit'][method]=best
            print(method,'rho,Q,E',*[round(best[j],3) if best[j]!=None else None for j in ['rho','Q','Ea_meV']],
                 'train/loo',round(best['train_rmse_percent'],2),round(best['loo_rmse_percent'],2),'errors',np.round(best['errors'],1),'end',best['prefix'])
        prof=[fit(l,y,train,'both',val) for val in np.r_[0.,np.logspace(1,10,37)]]
        out['rho_profile']=prof
        series=[]
        for rr,q,alpha,eta_e in itertools.product([1.,100.,1e4],[.1,1.],[0.,1.],[.1,1.,10.]):
            lv=loss(name,temps,rr,q,alpha,eta_e);fv=fit(lv,y,train,'thermal')
            series.append(dict(r=rr,q=q,alpha=alpha,eta_e=eta_e,lam=lv,fit=fv,prefix=prefix(err(y,fv['predicted']))))
        out['thermal_variants']=series
        for month in ('May','July'):
            records={r['T']:r for r in dec['data'] if r['sample']==sample and r['series']==month and r['T']>=50}
            items=[]
            for j,t in enumerate(temps):
                if t not in records:continue
                ft=records[t]['fit']; f50=records[50]['fit']
                tau=ft['common']['tau'];u=y[j];v50=f50['common']['tau']
                ratio=u*v50/tau
                idx=int(np.where(temps==250)[0][0])
                f250=records[250]['fit']
                def bound(ti,t250,lv):
                    return (ti/t250)*lv[j]/(lv[idx]*(1-u)) if u<1 else None
                tau_bs=z[records[t]['tag']+'/bootstrap_tau'];ref_bs=z[records[50]['tag']+'/bootstrap_tau']
                mid_bs=z[records[250]['tag']+'/bootstrap_tau']
                low=(1-u)/tau
                high=1/tau
                v=bound(tau,f250['common']['tau'],l) if 50<t<250 else None
                bb=None if v is None else np.percentile(bound(tau_bs,mid_bs,l),[2.5,97.5])
                sens=None if v is None else [bound(ft[k]['tau'],f250[k]['tau'],l) for k in ft]
                bounds36=None if v is None else [bound(tau,f250['common']['tau'],s['lam']) for s in series]
                # Alternative single effective thermal activation for how sensitive the bound is to reducing the barrier.
                alt=None if v is None else {str(E):bound(tau,f250['common']['tau'],np.exp(-E*.001/(kb*temps))) for E in (50,100,150,220,300)}
                delta=[(1-eta*u)/tau-(1-eta)/v50 for eta in [0.,1.]]
                items.append(dict(T=t,tau=tau,tau_interval=ft['common']['interval'],tau_window=[f['tau'] for f in ft.values()],
                    contrast=ft['common']['contrast'],U=u,rad_rel=ratio,rad_conditional_interval=np.percentile(u*ref_bs/tau_bs,[2.5,97.5]),
                    L_per_us=[low*1000,high*1000],delta_L_per_us=np.sort(delta)*1000,
                    total_per_us=1000/tau,escape_at_most=v,bootstrap_bound=bb,window_bounds=sens,rate_bounds=bounds36,alt_meV=alt))
            out['joint'][month]=items
    write(OUT/'comparison.json',ref)
if __name__=='__main__':main()
