from __future__ import annotations

from collections import deque
import hashlib
import json
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
from scipy import ndimage

OUT = Path(__file__).resolve().parent
REPO = OUT.parents[2]
BASE = OUT.parent / "2026-12-03_InGaN_QD_preliminary"
IN = REPO / "nextnano" / "input" / OUT.name
SPEC = json.loads((IN / "parameters.json").read_text(encoding="utf-8"))
SAMPLES = ("1537", "1541", "1542")
VOL_EPS = 3e-7
CONNECTIVITY = ndimage.generate_binary_structure(3, 1)
STEP_OFFSETS = ((0, 0, 1), (0, 0, -1), (0, 1, 0), (0, -1, 0), (1, 0, 0), (-1, 0, 0))
PATHS = {
    "wl": ("QD → central WL", "#2e63a0"),
    "matrix": ("Adjacent GaN in same period", "#9b5a0b"),
    "minus": ("Adjacent-period GaN, −c", "#00927c"),
    "plus": ("Adjacent-period GaN, +c", "#9c4668"),
}
PALETTE = {"GaN":"#eff2f6", "WL_In20":"#c5e8e3", "QD_In25":"#9dcec7",
           "Barrier_Al10":"#ffdfaa", "Barrier_Al20":"#eec68e"}
KANE_E = {"GaN": (17.292,16.265), "AlN": (16.972,18.165), "InN": (8.742,8.809)}
HBAR2_M2 = 0.0380998212


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def table(path):
    return np.loadtxt(path, skiprows=1, ndmin=2)


def field(path, components=None):
    with path.open("rb") as src:
        head=src.read(16384)
    finish=re.search(rb"(?m)^coord 3 [^\r\n]+",head).end()
    head=head[:finish].decode("ascii")
    dims=tuple(int(re.search(rf"(?m)^dim{k}\s*=\s*(\d+)",head)[1]) for k in (1,2,3))
    assert re.search(r"(?m)^data\s*=\s*double",head),path
    arrays={}
    for key, num, offset in re.findall(r"(?m)^(variable|coord) (\d+) .*?skip=(\d+) offset=0 stride=1",head):
        if key=="variable" and components is not None and int(num) not in components:
            continue
        shape=dims[::-1] if key=="variable" else (dims[int(num)-1],)
        arrays[key,int(num)]=np.memmap(path,mode="r",dtype="<f8",offset=int(offset),shape=shape)
    coords=tuple(arrays["coord",k] for k in (1,2,3))
    assert all(np.all(np.diff(axis)>0) for axis in coords),path
    return coords,tuple(arrays[key] for key in sorted(arrays) if key[0]=="variable")


def device(folder):
    fields=folder/"bias_00000"/"bandedges.fld"
    materials=folder/"Structure"/"materials.fld"
    vertex, arrays=field(fields)
    centers, (indices,)=field(materials)
    labels={}
    for line in materials.with_name("material_indices.txt").read_text().splitlines()[1:]:
        if line.strip():
            index,name=line.split(maxsplit=1)
            labels[int(index)]=name.strip()
    names=np.empty(indices.shape,dtype="U20")
    for index in np.unique(indices).astype(int):
        names[indices==index]=labels[int(index)]
    for vertices, axis in zip(vertex,centers):
        assert len(vertices)==2*len(axis),fields
        assert np.max(abs((vertices[::2]+vertices[1::2])/2-axis))<2.01e-4,fields
    def cell_mean(a):
        nz,ny,nx=indices.shape
        return np.asarray(a).reshape(nz,2,ny,2,nx,2).mean(axis=(1,3,5))
    ec=cell_mean(arrays[0])
    ev=np.maximum.reduce([cell_mean(arr) for arr in arrays[1:]])
    return centers,names,ec,ev


def weights(axis):
    widths=np.diff(axis)
    quadrature=np.zeros_like(axis)
    quadrature[:-1]+=widths/2
    quadrature[1:]+=widths/2
    return quadrature


def geometry_masks(axes,g):
    x,y,z=axes
    radial2=y[None,:,None]**2+x[None,None,:]**2
    depth=z[:,None,None]
    code=np.zeros((len(z), len(y), len(x)),dtype=np.uint8)
    for i in range(3):
        base=i*g["pitch_nm"]
        wl=base+g["AlGaN_nm"]
        top_wl=wl+g["WL_nm"]
        code[np.broadcast_to((depth>=base)&(depth<wl),code.shape)]=1
        code[np.broadcast_to((depth>=wl)&(depth<top_wl),code.shape)]=2
        eta=(depth-top_wl)/g["h_nm"]
        code[(eta>=0)&(eta<=1)&(eta**2+radial2/(g["D_nm"]/2)**2<=1)]=3
    barrier_top=3*g["pitch_nm"]
    code[np.broadcast_to((depth>=barrier_top)&(depth<barrier_top+g["AlGaN_nm"]),code.shape)]=1
    return code


def amplitude(folder, state, component=None):
    suffix=f"_{component}" if component else ""
    axes,values=field(folder/f"amplitude_k00000_{state:04d}{suffix}.fld")
    result=np.asarray(values[0])
    if len(values)>1:
        result=result+1j*values[1]
    return axes,result


def get_state(folder, state, g):
    axes,(prob,)=field(folder/f"probability_k00000_{state:04d}.fld")
    x,y,z=axes
    volume=weights(z)[:,None,None]*weights(y)[None,:,None]*weights(x)[None,None,:]
    mask=geometry_masks(axes,g)
    raw=float((volume*prob).sum())
    assert abs(raw-1)<VOL_EPS,folder
    amounts=[float((volume*prob)[mask==i].sum()/raw) for i in range(4)]
    peak=np.unravel_index(np.argmax(prob),prob.shape)
    return axes,volume,mask,prob,{"index":state,"norm":raw,"weight_GaN":amounts[0],
                                "weight_AlGaN":amounts[1],"weight_WL":amounts[2],
                                "weight_QD":amounts[3],"peak_xyz_nm":[float(x[peak[2]]),float(y[peak[1]]),float(z[peak[0]])]}


def candidate_spectrum(folder,g):
    energies=table(folder/"energy_spectrum_k00000.dat")
    result=[]
    for state,value in energies:
        _,_,_,_,info=get_state(folder,int(state),g)
        result.append({"energy_eV":float(value),**info})
    return sorted(result,key=lambda row:-row["energy_eV"])


def choose_seed(axes, mask, peak_xyz_nm):
    x,y,z=axes
    px,py,pz=peak_xyz_nm
    ix,iy,iz=np.argmin(abs(x-px)),np.argmin(abs(y-py)),np.argmin(abs(z-pz))
    if mask[iz,iy,ix]:
        return int(iz),int(iy),int(ix)
    points=np.argwhere(mask)
    diff=(z[points[:,0]]-pz)**2+(y[points[:,1]]-py)**2+(x[points[:,2]]-px)**2
    return tuple(int(v) for v in points[diff.argmin()])


def minimax_path(u,allowed,target,seed):
    assert allowed[seed] and np.any(target)
    candidates=np.unique(u[allowed])
    lo=int(np.searchsorted(candidates,max(u[seed],u[target].min())))
    hi=len(candidates)-1
    start=np.zeros(u.shape,dtype=bool)
    start[seed]=True
    while lo<hi:
        trial=(lo+hi)//2
        linked=ndimage.binary_propagation(start,structure=CONNECTIVITY,mask=allowed & (u<=candidates[trial]))
        if np.any(linked&target):
            hi=trial
        else:
            lo=trial+1
    threshold=float(candidates[lo])
    accessible=allowed & (u<=threshold)
    parents={seed:None}
    queue=deque([seed])
    shape=u.shape
    while queue:
        k,j,i=queue.popleft()
        prev=k,j,i
        if target[prev]:
            path=[]
            while prev is not None:
                path.append(prev)
                prev=parents[prev]
            path=path[::-1]
            assert np.max(u[tuple(np.asarray(path).T)])==threshold
            return threshold,np.asarray(path)
        for dk,dj,di in STEP_OFFSETS:
            neighbor=(k+dk,j+dj,i+di)
            a,b,c=neighbor
            if 0<=a<shape[0] and 0<=b<shape[1] and 0<=c<shape[2] and accessible[neighbor] and neighbor not in parents:
                parents[neighbor]=prev
                queue.append(neighbor)
    raise ValueError("Target has no connected path at final threshold.")


def escape_routes(mesh,info,g,carrier,region):
    axes,names,ec,ev=mesh
    x,y,z=axes
    p=g["pitch_nm"]
    b=p+g["AlGaN_nm"]
    q=b+g["WL_nm"]
    radius=g["D_nm"]/2
    depth=z[:,None,None]
    radius2=y[None,:,None]**2+x[None,None,:]**2
    outside=radius2>=(radius+1.0)**2
    is_gan=names=="GaN"
    central=(depth>=b)&(depth<2*p)
    source_name="QD_In25" if region=="QD" else "WL_In20"
    start=choose_seed(axes,central&(names==source_name),info["peak_xyz_nm"])
    u=ec if carrier=="electron" else -ev
    energy=info["energy_eV"] if carrier=="electron" else -info["energy_eV"]
    def windows(lo,hi):
        return np.broadcast_to((depth>=lo)&(depth<hi),u.shape)
    routing={
        "matrix":(windows(b,2*p), is_gan&outside&windows(q,2*p)),
        "minus":(windows(p-2.0,2*p),is_gan&outside&windows(p-2.0,p-0.25)),
        "plus":(windows(b,q+p+2.0),is_gan&outside&windows(q+p+0.25,q+p+2.0)),
    }
    if region=="QD":
        routing["wl"]=(windows(b,2*p),(names=="WL_In20")&outside&windows(b,q))
    results={}
    for tag,(allowed,target) in routing.items():
        threshold,raw=minimax_path(u,allowed,target,start)
        k,j,i=raw.T
        points=np.column_stack((x[i],y[j],z[k]))
        levels=u[k,j,i]
        saddle=int(np.argmax(levels))
        a=threshold-energy
        results[tag]={"barrier_eV":max(0.,a),"raw_difference_eV":a,"reference_carrier_energy_eV":energy,
                      "saddle_carrier_potential_eV":threshold,"saddle_path_index":saddle,
                      "start_material":str(names[start]),"end_material":str(names[k[-1],j[-1],i[-1]]),
                      "saddle_material":str(names[k[saddle],j[saddle],i[saddle]]),
                      "active_cells":int(allowed.sum()),"target_cells":int(target.sum()),
                      "path_grid_zyx":raw.tolist(),"path_xyz_nm":points.tolist(),"path_U_eV":levels.tolist(),
                      "path_materials":names[k,j,i].tolist()}
    return results


def p_coefficients(g):
    def interpolated(other,x):
        return tuple((1-x)*a+x*b for a,b in zip(KANE_E["GaN"],KANE_E[other]))
    energies=np.asarray([KANE_E["GaN"],interpolated("AlN",g["AlGaN_x"]),
                         interpolated("InN",g["WL_x"]),interpolated("InN",g["QD_x"])])
    return energies, np.sqrt(HBAR2_M2*energies)


def transition(quantum, e, v, g):
    eg=e["index"]
    vg=v["index"]
    ga=quantum/"Gamma"
    va=quantum/"kp6"
    axes,vol,mask,_,_=get_state(ga,eg,g)
    dims,fe=amplitude(ga,eg)
    assert all(np.array_equal(a,b) for a,b in zip(dims,axes))
    _,_,_,pv,_=get_state(va,vg,g)
    sum_prob=np.zeros(pv.shape)
    _,mat_coeff=p_coefficients(g)
    intensity={}
    z_integral={}
    norm_e=float(np.sum(abs(fe)**2*vol))
    assert abs(norm_e-1)<VOL_EPS
    for label,kind in (("x",1),("y",1),("z",0)):
        m_z=[]
        for spin in (1,2):
            dims,fv=amplitude(va,vg,f"{label}{spin}")
            assert all(np.array_equal(a,b) for a,b in zip(dims,axes))
            sum_prob+=abs(fv)**2
            m_z.append(np.sum(np.conjugate(fe)*fv*mat_coeff[mask,kind]*vol,axis=(1,2)))
        z_integral[label]=[[[float(v.real),float(v.imag)] for v in per_spin] for per_spin in m_z]
        intensity[label]=float(np.sum(abs(np.asarray(m_z).sum(axis=1))**2))
    assert float(np.max(abs(sum_prob-pv)))<1e-7, quantum
    return {"electron_index":eg,"valence_index":vg,
            "E_e_minus_E_v_eV":e["energy_eV"]-v["energy_eV"],
            "final_spin_summed_abs_M2_eV2_nm2":intensity,
            "in_plane_mean_abs_M2_eV2_nm2":(intensity["x"]+intensity["y"])/2,
            "z_nm":axes[2].tolist(),"amplitude_contributions_by_z_spin_real_imag_eV_nm":z_integral}


def output_sample(sample, sample_job, plot, spectral):
    g=SPEC["geometry"][sample]
    old=BASE/(sample+"_QD_center")
    folder=sample_job
    assert (folder/"job_done.txt").is_file(),folder
    assert digest(folder/"simulation_database.txt")==digest(old/"simulation_database.txt"),folder
    q=folder/"bias_00000"/"Quantum"/"active"
    electron_energy=float(table(q/"Gamma"/"energy_spectrum_k00000.dat")[0,1])
    _,_,_,_,e=get_state(q/"Gamma",1,g)
    e["energy_eV"]=electron_energy
    states=candidate_spectrum(q/"kp6",g)
    assert len(states)==24,folder
    v=next(row for row in states if row["weight_WL"]>=0.5)
    hole=next((row for row in states if row["weight_QD"]>=0.5),None)
    mesh=device(folder)
    electron_routes=escape_routes(mesh,e,g,"electron","QD")
    wl_routes=escape_routes(mesh,v,g,"hole","WL")
    qd_routes=escape_routes(mesh,hole,g,"hole","QD") if hole else None
    pair1=[row for row in states if abs(row["energy_eV"]-v["energy_eV"])<1e-7 and row["weight_WL"]>=0.5]
    matrix=[transition(q,e,entry,g) for entry in pair1]
    qd_matrix=transition(q,e,hole,g) if hole else None
    energies,p=p_coefficients(g)
    depth=mesh[0][2][:,None,None]
    middle_period=(depth>=g["pitch_nm"])&(depth<2*g["pitch_nm"])
    maxima={key:float(mesh[3][middle_period&(mesh[1]==key)].max()) for key in ("QD_In25","WL_In20")}
    all_items={"case":str(folder.relative_to(REPO)),"electron":e,"wl_hole":v,"qd_hole":hole,
               "valence_spectrum":states,"sampled_valence_edge_maxima_central_period_eV":maxima,
               "electron_escape":electron_routes,"wl_hole_escape":wl_routes,
               "qd_hole_escape":qd_routes,"optical_qd_e_wl_h":matrix,"optical_qd_e_qd_h":qd_matrix,
               "kane_E_eV_by_GaN_AlGaN_WL_QD":energies.tolist(),
               "kane_P_eV_nm_by_GaN_AlGaN_WL_QD":p.tolist(),
               "solver_files_sha256":{file.name:digest(file) for file in
                    [folder/"bias_00000"/"bandedges.fld",folder/"Structure"/"materials.fld",
                     next(folder.glob("*.nnp"))]}}
    plot_paths(plot,sample,g,electron_routes,wl_routes)
    plot_spectrum(spectral,sample,states,matrix)
    return all_items


def regions(ax, g):
    for i in range(3):
        base=i*g["pitch_nm"]
        wl=base+g["AlGaN_nm"]
        q=wl+g["WL_nm"]
        ax.axhspan(base,wl,color=PALETTE["Barrier_Al10"],lw=0,zorder=0)
        ax.axhspan(wl,q,color=PALETTE["WL_In20"],lw=0,zorder=0)
        t=np.linspace(0,np.pi/2,80)
        ax.fill_betweenx(q+g["h_nm"]*np.sin(t),0,g["D_nm"]/2*np.cos(t),
                         color=PALETTE["QD_In25"],zorder=0)
    ax.set_ylim(g["pitch_nm"]-3, 2*g["pitch_nm"]+g["AlGaN_nm"]+g["WL_nm"]+2.5)
    ax.set(xlim=(0,g["lateral_period_nm"]/2*np.sqrt(2)),xlabel="Radial distance (nm)",
           ylabel="Growth axis (nm)")


def plot_paths(axes,sample,g,er,hr):
    for trace,energy,data,label in ((axes[0],axes[1],er,"QD electron"),(axes[2],axes[3],hr,"WL hole")):
        regions(trace,g)
        trace.set_title(f"{sample} | {label} routes")
        energy.set_title(f"{sample} | {label} barriers")
        for tag,path in data.items():
            descr,color=PATHS[tag]
            coord=np.asarray(path["path_xyz_nm"])
            rad=np.linalg.norm(coord[:,:2],axis=1)
            length=np.concatenate(([0.],np.cumsum(np.linalg.norm(np.diff(coord,axis=0),axis=1))))
            levels=np.array(path["path_U_eV"])-path["reference_carrier_energy_eV"]
            top=path["saddle_path_index"]
            trace.plot(rad,coord[:,2],color=color,lw=1.2,alpha=.92)
            trace.scatter(rad[top],coord[top,2],s=17,color=color,marker="^")
            trace.scatter(rad[-1],coord[-1,2],s=14,color=color,marker="s")
            energy.plot(length,levels,color=color,lw=1.3)
            energy.scatter(length[top],levels[top],s=16,color=color,marker="^")
        trace.scatter(rad[0],coord[0,2],s=20,facecolor="white",edgecolor="black",zorder=5)
        energy.axhline(0.,lw=.75,ls=":",color="#536474")
        energy.set(xlabel="Distance along path (nm)",ylabel="Band edge − start level (eV)")
        energy.grid(alpha=.17)


def plot_spectrum(axes,sample,states,matrix):
    loc,opt=axes
    relative=np.asarray([row["energy_eV"]-states[0]["energy_eV"] for row in states])*1000
    loc.scatter(relative,[100*row["weight_WL"] for row in states],label="WL",color="#107f77",s=18)
    loc.scatter(relative,[100*row["weight_QD"] for row in states],label="QD",color="#a75126",s=20)
    loc.axhline(50,color="#6b6b6b",ls=":")
    loc.set(title=f"{sample} | {len(states)} valence states",xlabel="Valence energy relative to highest (meV)",
            ylabel="Probability in region (%)",ylim=(-3,103))
    loc.legend(fontsize=8)
    powers=[]
    for row in matrix:
        powers.append([row["final_spin_summed_abs_M2_eV2_nm2"][key] for key in ("x","y","z")])
    mean=np.mean(powers,axis=0)
    opt.bar(["x","y","z"],mean,color=("#507ab1","#669cbd","#be8167"),width=.6)
    opt.set(title=f"{sample} | QD electron and WL hole pair",
            ylabel=r"$|M|^2$ (eV$^2$ nm$^2$)")
    opt.ticklabel_format(style="sci",axis="y",scilimits=(-2,2))
    opt.grid(axis="y",alpha=.2)


def main():
    raw={}
    fig,ax=plt.subplots(3,4,figsize=(15,10.8),layout="constrained")
    spec,sp=plt.subplots(3,2,figsize=(10.5,10.2),layout="constrained")
    for idx,sample in enumerate(SAMPLES):
        record=output_sample(sample,OUT/(sample+"_valence24"),ax[idx],sp[idx])
        raw[sample]=record
        print(sample,len(record["valence_spectrum"]),
              "max QD hole weight",max(v["weight_QD"] for v in record["valence_spectrum"]))
        for key in ("electron_escape","wl_hole_escape"):
            print(key,{name:round(p["barrier_eV"],5) for name,p in record[key].items()})
        print("optics",[m["final_spin_summed_abs_M2_eV2_nm2"] for m in record["optical_qd_e_wl_h"]])
    fig.suptitle("Minimum-saddle paths through stored nextnano++ band-edge fields")
    handles=[plt.Line2D([0],[0],color=color,lw=2) for _,color in PATHS.values()]
    fig.legend(handles+[Patch(facecolor=PALETTE[k]) for k in ("Barrier_Al10","WL_In20","QD_In25")],
               [label for label,_ in PATHS.values()]+["AlGaN","WL","QD"],
               loc="outside lower center",ncols=4,fontsize=8,frameon=False)
    spec.suptitle("Valence localization and approximate polarization-resolved interband matrix elements")
    viz=OUT/"visualize"
    viz.mkdir(exist_ok=True)
    fig.savefig(viz/"escape_paths.png",dpi=155)
    spec.savefig(viz/"localization_and_optics.png",dpi=155)
    (OUT/"analysis.json").write_text(json.dumps({
        "samples":raw,"material_params_sha256":SPEC["params_sha256"],
        "Rinke_Table_V_Kane_EP_parallel_perpendicular_eV":KANE_E,
        "materials_optics_model":"Interpolate E_P linearly for local alloy, P=sqrt((hbar^2/2m0) E_P). Conduction Gamma spin channels are degenerate and spin is conserved. Sum final electron spin intensities; plots average highest two states when degenerate. No exciton, many-body correction, or PL occupation. M convention is hbar/m0 times momentum, in eV nm.",
        "paths_model":"Within-layer minima of maximum sampled carrier potential on a six-connected nonperiodic cell graph. Average eight points within each solver material cell, then Ue=Ec, Uh=-max(E_HH,E_LH,E_SO). Determine nearest cell of designated material to the probability peak. Restrict z intervals by routes; radial target outside R+1 nm. Choose shortest grid-step path at the exact attainable threshold. Positive saddle minus carrier eigenenergy. Negative differences stored, physical barrier reported zero. No rate, absorption, activation fit or tunneling calculation.",
        "input_view":"Compare states with >/=50% integrated QD probability. Native fields; no spatial smoothing beyond cell interpolation, intensity normalization, outlier filter, fitted baseline or spectrum fitting."
    },ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()

