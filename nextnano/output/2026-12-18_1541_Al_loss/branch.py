"""Two competing single-carrier excursions with a shared initial QD pair; no fitted rates."""
from al_profiles import OUT,pick,expE,json,np,sha,scales,Path
P=OUT/'profiles.json'
RHO=np.logspace(0,7,141)
def evaluate(data,r=1,q=1,alpha=1,only_down=None,include_e_wl=True,control=None,eta_e=1):
    # q is conditional loss after GaN arrival. An unsuccessful attempt returns to the departure state.
    c={}
    for car in ['h','e']:
        t=data[car]
        fac=eta_e if car=='e' else 1.
        def flux(which,direction):
            state=t if only_down is None or direction=='up' else only_down[car]
            v=expE(state[which][direction]['barrier'])
            if direction=='down' and control=='block':return 0.
            return v*q
        up,dn=flux('W','up'),flux('W','down')
        cap=expE(t['WQ'])/r
        wsum=up+dn+cap
        loss=(up+dn)/wsum
        c[car]=dict(return_Q=cap/wsum,W_up=up/wsum,W_down=dn/wsum,loss=loss)
        assert abs(loss+cap/wsum-1)<1e-12
        if 'Q' in t:
            exc=fac*expE(t['QW']) if car=='h' or include_e_wl else 0.
            q_up,q_dn=[fac*alpha*flux('Q',d) for d in ['up','down']]
            c[car].update(direct_up=q_up,direct_down=q_dn,excursion=exc,via_W_up=exc*up/wsum,
                          via_W_down=exc*dn/wsum,net=q_up+q_dn+exc*loss)
    if 'net' in c['h']:
        lam=c['h']['net']+c['e']['net']
        # Independent absorbing-chain check at a reference ratio with Q,Wh,We transient.
        a=1e-4
        den=a+sum(m['direct_up']+m['direct_down']+m['excursion'] for m in c.values())
        A=np.zeros((3,3))
        for j,m in enumerate(c.values(),1):
            A[0,j]=m['excursion']/den
            A[j,0]=m['return_Q']
        p=np.linalg.solve(np.eye(3)-A,[a/den,0,0])[0]
        assert abs(p-1/(1+lam/a))<2e-10
        c.update(total=lam,normalized_at_1e4=p,rho_half=1/lam if lam>0 else None)
    return c
def main():
    data=json.loads(P.read_text())
    cases=data['cases']
    def choose(n,**opts):return {c:pick(cases[n],c,**opts) for c in ['e','h']}
    series={}
    for n in cases:
        d=choose(n)
        ref=choose('Al00')
        row={}
        row['standard']=evaluate(d)
        row['no_down']=evaluate(d,control='block')
        row['only_down_varies']=evaluate(ref,only_down=d)
        row['fixed_down']=evaluate(d,only_down=ref)
        row['no_e_WL']=evaluate(d,include_e_wl=False)
        row['WL_only']=evaluate(d,alpha=0)
        row['varied']=[dict(r=r,q=q,alpha=alpha,eta_e=eta,result=evaluate(d,r,q,alpha,eta_e=eta))
                       for r in [1.,100.,10000.] for q in [.1,1.] for alpha in [0.,1.] for eta in [.1,1.,10.]]
        row['field']=[dict(s=s,result=evaluate(choose(n,s=s))) for s in scales]
        row['numerics']=[dict(setting=opts,result=evaluate(choose(n,**opts))) for opts in [
                    dict(x=15.7),dict(x=22.5),dict(reach=.7),dict(reach=2.),dict(window=(2.5,2.5)),dict(window=(3.5,5.5))]]
        row['curve']=(1/(1+RHO*row['standard']['total'])).tolist()
        series[n]=row
        j=row['standard']
        print(n,'nominal',j)
        print('no_down,only_down_varies,fixed_down,no_e_WL,WL_only',*[row[k]['total'] for k in ('no_down','only_down_varies','fixed_down','no_e_WL','WL_only')])
        print('field h_W return',*[i['result']['h']['return_Q'] for i in row['field']])
        print('geometry',*[i['result']['total'] for i in row['numerics']])
    pairs={}
    for n,m in [('Al10','Al00'),('Al20','Al00'),('Al20','Al10')]:
        a,b=series[n],series[m]
        ratios=np.array([k['result']['total']/u['result']['total'] for k,u in zip(a['varied'],b['varied'])])
        stats=dict(n=int(ratios.size),n_smaller=int((ratios<1).sum()),minimum=ratios.min(),maximum=ratios.max(),
                   direct_included_range=[ratios[[v['alpha']==1 for v in a['varied']]].min(),ratios[[v['alpha']==1 for v in a['varied']]].max()])
        print(n,m,stats)
        pairs[n+' over '+m]=stats
    obs=data['measured']
    check={}
    for name,key in [('Al00','1537'),('Al10','1541'),('Al20','1542')]:
        assert obs[key]['temperature_K'][-1]==300
        fraction=obs[key]['relative_percent_at_50K'][-1]/100
        check[name]=dict(sample=key,measured=fraction,required_rho=(1/fraction-1)/series[name]['standard']['total'])
    for name,v in check.items():
        v['if_1537_reference']=1/(1+check['Al00']['required_rho']*series[name]['standard']['total'])
        print(name,v)
    (OUT/'branching.json').write_text(json.dumps(dict(profiles_sha=sha(P),script_sha=sha(Path(__file__)),rho=RHO.tolist(),results=series,ratios=pairs,escape_only_consistency=check),
              indent=1,allow_nan=False)+'\n')
if __name__=='__main__':main()
