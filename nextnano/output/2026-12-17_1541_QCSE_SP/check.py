from states import *
def check(name):
    spec["cases"].update(json.loads((IN/"screened.json").read_text())["cases"])
    g=spec["cases"][name]["geometry"]
    d=audit(name)
    q=OUT/name/"bias_00000/Quantum/active"
    a,vol,mask,pe,_=R.get_state(q/"Gamma",1,g)
    ph=R.get_state(q/"kp6",1,g)[3]
    J=prev["interaction"](a,pe,ph,EPS,.22)
    gap=d["e"][0]-d["v"][0]
    props=dict(geometry=g,gap=gap,J_eV=J,photon_eV=gap-J,nm=HC/(gap-J),audit=d)
    print(name,g["D_nm"],g["h_nm"],gap,J,gap-J,HC/(gap-J))
    return props
if __name__=="__main__":
    d={name:check(name) for name in sys.argv[1:]}
    (OUT/"screened_checks.json").write_text(json.dumps(d,indent=2)+"\n")
