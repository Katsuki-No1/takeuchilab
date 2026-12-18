"""Leave 5 mW out of the drive interpolation. Not an independent validation dataset."""
import states as st
import numpy as np
from states import OUT,HC
import json
def predict(dev,r,evaluate):
    results={}
    for key,w in [("linear",4/9),("log",float(np.log10(5)))]:
        a,b=evaluate(r["low"]),evaluate(r["high"])
        u=(1-w)*a+w*b
        result=dev(u,key)
        results[key]=dict(low=a,high=b,weight=w,drive=u,result=result,
            residual_nm=result["nm"]-514.8,residual_meV=(result["photon_eV"]-HC/514.8)*1000)
    return results
if __name__=="__main__":
    r=json.loads((OUT/"states.json").read_text())["summary"]
    dev=st.Device()
    data=predict(lambda n,key:dev.results(n,key,{},detailed=True)[0],r,lambda entry:entry["N"])
    (OUT/"power.json").write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
