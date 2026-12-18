"""Conditional escape to the laterally extended WL region and WKB diagnostic."""
from states import *
import scipy.linalg as la
C=.0380998212
def mean8(x):
    for i in range(3):
        f=np.moveaxis(x,i,0)
        x=np.moveaxis((f[:-1]+f[1:])/2,0,i)
    return x
def zstate(z,V,m,mat,window):
    # Piecewise material on physical cells. Linear element kinetic term, lumped potential.
    lo,hi=window
    a=np.argmin(abs(z-wl0+lo));b=np.argmin(abs(z-base-hi))
    dz=np.diff(z[a:b+1])
    wt=(dz[1:]+dz[:-1])/2
    k=C/m[a:b]/dz
    v=V[a:b]*dz/2
    diag=(k[1:]+k[:-1]+v[1:]+v[:-1])/wt
    d,u=la.eigh_tridiagonal(diag,-k[1:-1]/np.sqrt(wt[1:]*wt[:-1]))
    p=np.pad(u**2/wt[:,None],[(1,1),(0,0)])
    w=(p[:-1]+p[1:])*dz[:,None]/2
    assert abs(w[:,0].sum()-1)<1e-8
    return d,w,a,b
def opacity(v,m,dx,ml,Ek):
    # Plane-wave reservoirs adjacent to the same discretized barrier, BDD continuity.
    if min(v)<=0:return None
    kap=np.sqrt(m*v/C)
    S=float(dx@kap)
    a=kap/m
    M=np.eye(2)
    for ka,delta,ad in zip(kap,dx,a):
        ch,sh=np.cosh(ka*delta),np.sinh(ka*delta)
        M=np.array([[ch,sh/ad],[sh*ad,ch]])@M
    r=np.sqrt(Ek/(C*ml))
    exact=4/((M[0,0]+M[1,1])**2+(r*M[0,1]-M[1,0]/r)**2)
    grad=abs(np.diff(kap))/(.5*(dx[:-1]+dx[1:]))/(.5*(kap[:-1]+kap[1:]))**2
    return dict(action=S,exp_WKB=np.exp(-2*S),T_matrix=exact,ratio=np.exp(-2*S)/exact,
                max_smoothness=max(grad),lead_kinetic_eV=Ek)
def compute(alt=False):
    data=OUT/("condition.json" if alt else "states.json")
    fields=np.load(OUT/("condition.npz" if alt else "fields.npz"))
    s=json.loads(data.read_text())
    ref=s.get("source_reference","polar")
    xyz,phi=potential(ref)
    centres,names,ec,ev=R.device(OUT/ref)
    D=s["metadata"]["geometry"]["D_nm"]
    x,y,z=xyz
    X,Y,Z=centres
    iy=int(np.argmin(abs(Y)))
    # Use +x side, reflect about x=23 nm. Start at the nominal island footprint.
    # The cell centred at 8.075 nm contains QD. Continue the first external
    # column (9.025 nm) inwards by 0.2405 nm to the nominal footprint.
    xx=np.flatnonzero(X>D/2)
    dx=np.diff(np.r_[D/2,x[xx+1]])
    assert abs(dx.sum()*2-(46-D))<1e-8 and min(dx)>0
    mats=(json.loads((IN/"screened.json").read_text()) if alt else spec)["cases"][ref]["materials"]
    records=[]
    for tag in ["dark","low","cw","high","flat","cw0","cw2","fixed"]:
        if tag not in s["summary"]: continue
        r=s["summary"][tag]
        dv=mean8(fields[tag+"/correction"])
        for what in ("e","h"):
            electron=what=="e"
            levels=np.array(r["ee"] if electron else r["ev"])*(1 if electron else -1)
            occ=np.array(r["occ_"+what])
            potentials=(ec-dv) if electron else (-ev+dv)
            for win in [(2.5,2.5),(3.5,3.5),(3.5,5.5)]:
                traces=[]
                for i in xx:
                    mnames=names[:,iy,i]
                    v=potentials[:,iy,i]
                    p=[mats[k] for k in mnames]
                    mz=np.array([u["me_parallel"] if electron else -1/(u["A1"]+u["A3"]) for u in p])
                    mx=np.array([u["me_perpendicular"] if electron else -1/(u["A2"]+u["A4"]) for u in p])
                    d,w,a,b=zstate(z,v,mz,mnames,win)
                    assert not any(k.startswith("QD_") for k in mnames[a:b])
                    W=w[mnames[a:b]=="WL_In10"].sum(axis=0)
                    shoulder=v[a:b][Z[a:b]<wl0].max()
                    traces.append(dict(x=X[i],bottom=z[a],top=z[b],width=dx[len(traces)],sub_eV=d[0],
                         mass=1/(w[:,0]@(1/mx[a:b])),WL=W[0],lower_peak=shoulder,upper_peak=v[a:b][Z[a:b]>base].max(),
                         qualified=bool(W[0]>=.5 and d[0]<shoulder),next_eV=d[1],next_WL=W[1],
                         z=z[a:b+1].tolist(),band=v[a:b].tolist(),cell_weight=w[:,0].tolist()))
                prof=np.array([t["sub_eV"] for t in traces])
                m=np.array([t["mass"] for t in traces])
                barrier=prof.max()-levels[0]
                def reflect(vec):return np.r_[vec,vec[::-1]]
                wkb=[opacity(reflect(prof-levels[0]),reflect(m),reflect(dx),m[0],ke) for ke in (.01,.05,.1)]
                # A length sensitivity only, not a re-solved 2.556 nm double dot.
                short=[opacity(reflect(prof-levels[0]),reflect(m),reflect(dx)*2.556/(46-D),m[0],ke) for ke in (.01,.05,.1)]
                temp=[]
                for T in (25,50,100,150,200,250,300):
                    b=np.exp(-np.maximum(prof.max()-levels,0)/(KB*T))
                    # Only the 25 K occupations are available. No hot occupations fabricated.
                    weighted=(occ@b/occ.sum()) if T==25 and occ.sum()>0 else None
                    temp.append(dict(T=T,escape_over_attempt=b[0],occupied_average=weighted,
                         target_equal_capture_no_loss=b[0]*.5,target_capture_equals_loss=b[0]*.25))
                records.append(dict(tag=tag,carrier=what,window=win,E0=levels[0],edge=prof[-1],saddle=prof.max(),
                     offset=barrier,qualified_all=all(t["qualified"] for t in traces),traces=traces,
                     wkb=wkb,scaled_to_2p556_nm=short,temperature=temp))
                if win[0]==3.5 and win[1]==3.5:
                    print(tag,what,"meV, WL edge, min, k25,k300, S, grad, ratio",round(1000*barrier,2),
                         round(traces[-1]["WL"],3),round(min(t["WL"] for t in traces),3),
                         temp[0]["escape_over_attempt"],temp[-1]["escape_over_attempt"],wkb[1])
    (OUT/("conditional_transport.json" if alt else "transport.json")).write_text(json.dumps(dict(states_sha256=sha(data),T0=25,
       y=Y[iy],period=46.,d_nm=46-D,temperatures_conditional=True,results=records,
       short_gap_source="data_PL/output/2026-12-12_1541_transfer_validation/README.md",source_hash=sha(Path(__file__))),
       indent=2,ensure_ascii=False,allow_nan=False)+"\n")
if __name__=="__main__":compute("second" in sys.argv)
