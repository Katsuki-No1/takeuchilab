"""Re-use the 3D solver with an explicitly imposed compensating background."""
import sys,json
import numpy as np
import states as st
import transport as tr
from scipy.optimize import brentq
from states import IN,OUT,HC,sha
def select(polar,flat):
    cfg=json.loads((IN/"screened.json").read_text())
    cases=cfg["cases"]
    assert cases[polar]["geometry"]==cases[flat]["geometry"]
    st.spec["cases"].update(cases)
    geom=cases[polar]["geometry"]
    st.g.update(geom)
    st.D=tr.D=geom["D_nm"]
    st.apex=st.base+geom["h_nm"]
    # Map only the folder names, keeping the actual case IDs for file checks.
    paths={"polar":polar,"flat":flat}
    audit0=st.audit
    st.audit=lambda tag:audit0(paths[tag])
    class Locations:
        def __truediv__(self,k):return OUT/paths.get(k,k)
    st.OUT=Locations()
    # Keep all stored material names, including the QD name in the volume integrals.
    integ=st.lib["integrate"]
    st.lib["integrate"]=lambda a,b,c,d,*rest:integ(a,b,c,"QD_In40",*rest)
    return cases[polar]["source_fraction"]
def execute(polar,flat):
    scale=select(polar,flat)
    dev=st.Device()
    raw=dev.solver.calc
    store=dict(x=dev.axes[0],y=dev.axes[1],z=dev.axes[2],cell_y0=dev.cells[:,len(dev.axes[1])//2-1,:])
    out=dict(source_reference=polar,zero_reference=flat,scale=scale,native=dev.native,
             cwpl=st.lib["cwpl"](),targets=st.spec["targets_eV"],summary={},scan=[],
             metadata=dict(temperature_K=25,epsilon=st.EPS,geometry=st.g),
             hashes={str(k):sha(k) for k in [IN/"screened.json",OUT/"project.py",OUT/"states.py"]})
    def save():
        (OUT/"condition.json").write_text(json.dumps(out,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
        np.savez_compressed(OUT/"condition.npz",**store)
    evaluated={}
    def trial(s,n,label="scan",reduced=False):
        if label=="scan" and (n,s) in evaluated: return evaluated[n,s]
        offset=(s/scale-1)*(dev.bare-dev.flat)
        dev.solver.calc=lambda charge,eps:offset+raw(charge,eps)
        r,x=dev.results(n,label,store,guess=dev.group(offset[dev.solver.take]),reduced=reduced,detailed=label!="scan")
        r.update(source_fraction=s,Vref=dev.drop/scale,screen_drop=1-scale*r["V_drop"]/dev.drop)
        if label=="scan":
            out["scan"].append(r)
            evaluated[n,s]=r["photon_eV"]
        else: out["summary"][label]=r
        return r["photon_eV"]
    trial(0,0,"flat")
    trial(scale,0,"reference")
    save()
    # Find the residual source fraction at fixed N, not a conversion of optical power to N.
    for n,key,nm in [(0,"dark",530),(1,"cw",514.8),(1,"high",507),(1,"low",520),(0,"cw0",514.8),(2,"cw2",514.8)]:
        target=HC/nm
        def objective(s):return trial(s,n)-target
        vals=[objective(s) for s in (0,scale)]
        s=brentq(objective,0,scale,xtol=.0002) if vals[0]*vals[1]<=0 else [0.,scale][int(abs(vals[1])<abs(vals[0]))]
        trial(s,n,key)
        r=out["summary"][key]
        r.update(target_nm=nm,bracketed=bool(vals[0]*vals[1]<=0))
        print("residual source",key,s,"V",r["V_drop"],"at",r["nm"],flush=True)
        if key=="cw":
            trial(s,n,"reduced",True)
            trial(out["summary"]["dark"]["source_fraction"],n,"fixed")
        save()
    from power import predict
    def probe(s,key):
        trial(s,1,key)
        return out["summary"][key]
    out["power"]=predict(probe,out["summary"],lambda item:item["source_fraction"])
    save()
    print("DONE")
if __name__=="__main__":execute(*sys.argv[1:])
