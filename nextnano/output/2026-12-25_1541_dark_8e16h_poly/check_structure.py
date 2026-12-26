"""Check material profiles, strain-to-polarization conversion and WL spans."""
from pathlib import Path
import sys
import runpy
import json
import hashlib
import numpy as np

out=Path(__file__).resolve().parent
inp=out.parents[1]/"input"/out.name
case=json.loads((inp/"variants.json").read_text())["cases"]["Al10"]
reader=runpy.run_path(str(out.parent/"2026-12-03_InGaN_QD_escape_optics/analyze.py"))
field=reader["field"]
device=Path(sys.argv[1]) if len(sys.argv)>1 else out/"Al10"
assert hashlib.sha256((device/"Al10.nnp").read_bytes()).hexdigest()==case["sha256"]
st=device/"Structure"
strain=device/"Strain"
labels={int(k):v for k,v in (line.split() for line in (st/"material_indices.txt").read_text().splitlines()[1:] if line.strip())}
(X,Y,Z),(idx,)=field(st/"materials.fld")
_,(xx,yy,zz,xy,xz,yz)=field(strain/"strain_simulation.fld")
(x,y,z),(piezo,)=field(strain/"polarization_charge_density_piezo.fld")
_,(pyro,)=field(strain/"polarization_charge_density_pyro.fld")
def prop(k):
    return sum((idx==n)*case["materials"][labels[n]][k] for n in np.unique(idx))

def mean_plane(v):
    return np.average(np.average(v,axis=2,weights=np.diff(x)),axis=1,weights=np.diff(y))

def surf(v):
    return np.trapezoid(np.trapezoid(v,x=x,axis=2),x=y,axis=1)/np.ptp(x)/np.ptp(y)

pz=prop("e31")*(xx+yy)+prop("e33")*zz
sp=prop("Psp")
scale=(z[2:]-z[:-2])*.5*1.602176634e-4
result={}
for name,P,rho in [("piezo",pz,piezo),("pyro",sp,pyro)]:
    predicted=-np.diff(mean_plane(P))
    actual=surf(rho)[1:-1]*scale
    error=float(np.max(abs(predicted-actual)))
    result[name+"_max_error_C_m2"]=error
    assert error<1e-9
geom=case["geometry"]
result["WL"]=[]
for i in range(3):
    mid=geom["pitch_nm"]*i+geom["AlGaN_nm"]+geom["WL_nm"]/2
    k=int(np.argmin(abs(Z-mid)))
    assert [labels[n] for n in np.unique(idx[k])]==["WL_In10"]
    rows=[j for j in range(len(Z)) if abs(Z[j]-mid)<.5 and np.all(idx[j]==idx[k,0,0])]
    result["WL"].append(dict(layer=i+1,selected_cell_z_nm=Z[k],z_cells=rows,
                             x_span_nm=[x[0],x[-1]],y_span_nm=[y[0],y[-1]]))
result["grid_points_xyz"]=[len(x),len(y),len(z)]
print(result)
(out/"structure_check.json").write_text(json.dumps(result,indent=2)+"\n")
