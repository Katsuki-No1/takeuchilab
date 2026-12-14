from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigsh

from analyze import BASE, OUT, SPEC, device


SAMPLE = "1541"
KINETIC = 0.0380998212
STATES_NEAR_TRIAL = 16


def hamiltonian(u, names, widths, inside, masses):
    dims=u.shape
    ng=np.full(dims,-1,dtype=int)
    ng[inside]=np.arange(inside.sum())
    xx,yy,zz=widths
    vol=zz[:,None,None]*yy[None,:,None]*xx[None,None,:]
    mass=[]
    for dim in (0,1,2):
        field=np.empty(dims)
        for name,value in masses.items():
            field[names==name]=value[0 if dim==0 else 1]
        mass.append(field)
    diag=u[inside].copy()
    links=[[],[],[]]
    for axis, w in enumerate((zz,yy,xx)):
        length=w.reshape(tuple(len(w) if i==axis else 1 for i in range(3)))
        length=np.broadcast_to(length,dims)
        area=vol/length
        low=(slice(None),)*axis+(slice(None,-1),)
        upper=(slice(None),)*axis+(slice(1,None),)
        n0,n1=ng[low],ng[upper]
        inv_dist=(mass[axis][low]*length[low]+mass[axis][upper]*length[upper])/2
        coupling=KINETIC*area[low]/inv_dist
        both=(n0>=0)&(n1>=0)
        ids0,ids1=n0[both],n1[both]
        v0,v1=vol[low][both],vol[upper][both]
        t=coupling[both]
        np.add.at(diag,ids0,t/v0)
        np.add.at(diag,ids1,t/v1)
        weight=-t/np.sqrt(v0*v1)
        links[0].extend((ids0,ids1))
        links[1].extend((ids1,ids0))
        links[2].extend((weight,weight))
        wall=2*KINETIC/(mass[axis]*length**2)
        for active,neighbor,which in ((n0,n1,low),(n1,n0,upper)):
            end=(active>=0)&(neighbor<0)
            np.add.at(diag,active[end],wall[which][end])
        for edge in (0,-1):
            at=(slice(None),)*axis+(edge,)
            ok=ng[at]>=0
            np.add.at(diag,ng[at][ok],wall[at][ok])
    ar=np.arange(len(diag))
    links[0].append(ar)
    links[1].append(ar)
    links[2].append(diag)
    values=np.concatenate(links[2])
    rows=np.concatenate(links[0])
    cols=np.concatenate(links[1])
    result=coo_matrix((values,(rows,cols)),shape=(len(diag),len(diag))).tocsc()
    assert (result-result.T).nnz==0
    return result


def main():
    g=SPEC["geometry"][SAMPLE]
    source=BASE/f"{SAMPLE}_QD_center"
    axes,names,_,ev=device(source)
    x,y,z=axes
    xyz=tuple(np.asarray(axis) for axis in axes)
    def width(axis):
        faces=np.r_[axis[0]-(axis[1]-axis[0])/2,(axis[1:]+axis[:-1])/2,
                    axis[-1]+(axis[-1]-axis[-2])/2]
        return np.diff(faces)
    sizes=tuple(width(axis) for axis in xyz)
    win=g["central_quantum_box_nm"]
    def in_range(coord,name):
        return (coord>=win[name][0]) & (coord<=win[name][1])
    selected=in_range(z,"z")[:,None,None]&in_range(y,"y")[None,:,None]&in_range(x,"x")[None,None,:]
    u=-ev
    qd=(names=="QD_In25") & selected
    wl=(names=="WL_In20") & selected
    m={label:(-1/(val["A1"]+val["A3"]),-1/(val["A2"]+val["A4"]))
       for label,val in SPEC["materials"].items()}
    only=hamiltonian(u,names,sizes,qd,m)
    guess,_=eigsh(only,k=1,which="SA",tol=1e-8)
    trial=float(guess[0])
    continuous=hamiltonian(u,names,sizes,selected,m)
    values,states=eigsh(continuous,k=STATES_NEAR_TRIAL,sigma=trial,which="LM",tol=1e-8)
    err=np.linalg.norm(continuous@states-states*values[None,:],axis=0)
    assert np.max(err)<1e-7
    entries=[]
    p_mask=qd[selected]
    w_mask=wl[selected]
    powers=abs(states)**2
    total_q=powers[p_mask].sum(axis=0)
    total_w=powers[w_mask].sum(axis=0)
    for h,qp,wp,norm_error in zip(values,total_q,total_w,err):
        entries.append({"hole_energies_eV":float(h),"valence_reference_eV":float(-h),
                        "weight_QD":float(qp),"weight_WL":float(wp),"residual":float(norm_error)})
    fig,ax=plt.subplots(figsize=(8.4,4.6),layout="constrained")
    ax.scatter(-values,100*total_q,label="QD",color="#a75024")
    ax.scatter(-values,100*total_w,label="WL",color="#168578")
    ax.axhline(50,ls=":",color="#7e8790")
    ax.axvline(-trial,ls="--",color="#536073",label="Dot-only search reference")
    ax.set(title="1541 | Scalar HH screening below the native valence-state window",
           xlabel="Valence energy on the retained nextnano reference (eV)",ylabel="Integrated probability (%)",ylim=(0,103))
    ax.grid(alpha=.2)
    ax.legend()
    path=OUT/"visualize"/"1541_targeted_hh.png"
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path,dpi=155)
    (OUT/"1541_targeted_hh.json").write_text(json.dumps({
        "sample":SAMPLE,"parent_result":str(source.relative_to(OUT.parents[2])),
        "vdot_sampled_max_eV":float(ev[qd].max()),"vwl_sampled_max_eV":float(ev[wl].max()),
        "dot_only_reference_valence_eV":-trial,"central_box_nm":win,
        "dofs_connected_box":int(selected.sum()),"dofs_dot_only":int(qd.sum()),
        "targeted_states":entries,"HH_effective_masses_mc_mt_over_m0":m,
        "method":"Scalar HH Hamiltonian with U_h=-max(HH,LH,SO) on stored nextnano field. Applied on the box of the previous 6-band solve using a finite-volume grid. Diagonal symmetric form using cell-volume factors, series mass interface flux, hard wall at exterior. First solve masked dot volume with artificial hard wall to find only an energy to target; remove the artificial wall, solve closest 16 eigenstates in the connected box and classify by QD/WL integration. No refit or change of nextnano material values. This diagnostic omits valence mixing and is not a substitute for a 6-band QD hole state."
    },indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print("reference", -trial, "energy range",(-values.max(),-values.min()),
          "max QD",total_q.max(), "WL in that state",total_w[total_q.argmax()])


if __name__=="__main__":
    main()

