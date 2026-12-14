"""1541 mechanism comparison with shared observation rules and temperature holdouts."""
import csv
import itertools
import json
from pathlib import Path
from runpy import run_path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares
from scipy.special import softmax

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
PREVIOUS = OUT.parent / "2026-12-11_1541_TEM_transfer" / "simulate.py"
READER = ROOT / "nextnano/output/2026-12-03_InGaN_QD_escape_optics/analyze.py"
OLD = run_path(str(PREVIOUS))
KB = OLD["KB"]
MODES = ("No transfer", "WL", "GaN matrix", "Direct tunnel")
CONTROLS = ("GaN loss only", "Radiative slope")
COLORS = ("#343944", "#007f84", "#be5a23", "#6551a3", "#8b5836", "#5c7831")
SHORT = ("None", "WL", "Matrix", "Tunnel", "GaN loss", "Rad. slope")
LIMITS = {"WL": 1., "GaN matrix": 1e4, "GaN loss only": 1e4, "Direct tunnel": .3}
RATE_SCALE = {"WL": 1., "GaN matrix": 1e2, "GaN loss only": 1e2, "Direct tunnel": .001}
TIF_ROOT = Path("/mnt/c/Users/clann/Documents/takeuchi_lab/学会/学会data/InGaNQD(2025)/InGaN QD TEM/1541/dm3+tif")


def save(fig, name):
    fig.savefig(OUT / "visualize" / (name + ".png"), dpi=160, facecolor="white")
    plt.close(fig)


def barriers(manifest, rows, arrays):
    reader = run_path(str(READER))
    output = OLD["NN"]
    energies, all_barriers, records = [], [], []
    for row in rows:
        case = row["case"]
        path = output / case
        fields = [path / "bias_00000/bandedges.fld", path / "Structure/materials.fld",
                  path / "Structure/material_indices.txt"]
        assert (path / "job_done.txt").is_file()
        assert OLD["sha"](path / (case + ".nnp")) == row["input_sha256"]
        xyz, names, ec, _ = reader["device"](path)
        x, y, z = xyz
        depth = z[:, None, None]
        radius = np.hypot(y[None, :, None], x[None, None, :])
        g = manifest["cases"][case]["geometry"]
        p = g["pitch_nm"]
        top = p + g["AlGaN_nm"] + g["WL_nm"]
        tip = top + g["h_nm"]
        dot = (names == "QD_In18p85") & (depth >= top) & (depth < 2*p)
        gan = (names == "GaN") & (depth >= top) & (depth < 2*p)
        allowed = dot | gan  # No wetting layer or periodic edges in the path search.
        seed = reader["choose_seed"](xyz, dot, row["electron"]["peak_xyz_nm"])
        far = gan & (radius >= 20.) & (abs(depth - (top + 3.5)) <= .35)
        ref = float(np.median(ec[far]))
        energy = row["electron_eV"]
        energies.append(energy - ref)
        paths = {}
        for label, target in (
            ("cap", gan & (radius <= 2.) & (depth >= tip + .25)),
            ("lateral", gan & (radius >= g["D_nm"]/2 + 2.) &
             (depth >= top + .5) & (depth <= top + 4.)),
        ):
            saddle, route = reader["minimax_path"](ec, allowed, target, seed)
            k, j, i = route.T
            points = np.column_stack((x[i], y[j], z[k]))
            paths[label] = dict(xyz_nm=points.tolist(), ec_minus_e_eV=(ec[k,j,i]-energy).tolist(),
                                saddle_eV=saddle, barrier_eV=max(0., saddle-energy),
                                saddle_index=int(np.argmax(ec[k,j,i])), n_target=int(target.sum()))
        all_barriers.append([p["barrier_eV"] for p in paths.values()])
        j = int(np.argmin(abs(y)))
        arrays.update({f"{case}/x": x, f"{case}/z": z, f"{case}/ec_y0_relative": ec[:,j,:]-energy,
                       f"{case}/materials_y0": names[:,j,:]})
        records.append(dict(case=case, reference_GaN_eV=ref, aligned_electron_eV=energy-ref,
                            ref_cell_count=int(far.sum()), ref_spread_eV=float(np.ptp(ec[far])),
                            fields={str(f.relative_to(ROOT)): OLD["sha"](f) for f in fields},
                            paths=paths))
        print(case, "Ec-aligned level", energy-ref, "barriers", all_barriers[-1], flush=True)
    return np.asarray(energies), np.asarray(all_barriers), records


def projected_pairs(manifest, caps, rows, tolerance=2.):
    """Projected in-layer pair candidates. Edge gaps do not establish 3D separations."""
    source = ROOT / manifest["TEM_path"]
    with source.open(encoding="utf-8-sig", newline="") as handle:
        table = list(csv.DictReader(handle))
    dots = [{**d, **{key: float(table[d["line"]-2][key])
                      for key in ("x0_nm", "ybase_nm", "x0_px", "ybase_px")}}
            for d in manifest["TEM_rows"]]
    for d in dots:
        row = table[d["line"]-2]
        assert row["Label"] == d["label"] and row["Image"] == d["image"]
        assert float(row["D_nm"]) == d["D_nm"]
    kernel = np.zeros((4, 4))
    pairs = []
    for a, b in itertools.combinations(dots, 2):
        if a["image"] != b["image"] or a["group"] != b["group"]:
            continue
        dx = abs(a["x0_nm"]-b["x0_nm"])
        dy = abs(a["ybase_nm"]-b["ybase_nm"])
        if dy > tolerance or a["bin"] == b["bin"]:
            continue
        gap = dx - (a["D_nm"]+b["D_nm"])/2
        i, j = a["bin"]-1, b["bin"]-1
        # Rectangular GaN barrier proxy using the smaller lateral escape barrier.
        # Any projection overlap is unresolved; use zero only as a sensitivity bound.
        mass = min(rows[i]["material_check"]["GaN"]["me_perpendicular"],
                   rows[j]["material_check"]["GaN"]["me_perpendicular"])
        attenuation = float(np.exp(-2*max(gap, 0)*np.sqrt(mass*min(caps[i,1], caps[j,1])/.0380998212)))
        kernel[j,i] += attenuation
        kernel[i,j] += attenuation
        pairs.append(dict(a=a["line"], b=b["line"], image=a["image"], bins=[i+1,j+1],
                          base_difference_nm=dy, edge_gap_nm=gap, wkb_proxy=attenuation))
    counts = np.bincount([d["bin"] for d in dots], minlength=5)[1:]
    # Number of projected pairs per starting dot, before energy relaxation.
    kernel /= counts[None, :]
    assert np.max(kernel.sum(axis=0)) > 0
    return dots, pairs, kernel


class Comparison:
    def __init__(self, ctx, energy, matrix_gap, kernel, photon_shift=0., width=.06,
                 tail_start=350.):
        _, _, _, counts, cfg, cw, _, _, traces = ctx
        self.cw = cw
        self.traces = traces
        self.ct = cw[:,0].astype(int)
        self.tt = np.array(sorted(traces))
        self.temp = np.union1d(self.ct, self.tt)
        self.f = counts.sum(axis=0)/counts.sum()
        self.cfg = cfg
        self.weights = OLD["band_weight"]({**cfg, "photon": cfg["photon"]+photon_shift},
                                          {"sigma_eV": width})
        self.tail = {t: traces[t]["tfit"] >= tail_start for t in self.tt}
        self.data = {t: self.contrast(traces[t]["y"], t) for t in self.tt}
        self.coeff = {}
        self.energy = energy
        for t in self.temp:
            beta = 1/(KB*t)
            wl = 1000*np.exp(-cfg["gap"]*beta)
            pw = softmax(np.log(self.f)-(cfg["gap"]+energy)*beta)
            ma = np.exp(-matrix_gap*beta)
            pm = softmax(np.log(self.f)-(matrix_gap+energy)*beta)
            downhill = energy[None,:]-energy[:,None]
            boson = np.zeros((4,4))
            nz = abs(downhill) > 0
            boson[nz] = np.exp(-np.maximum(0,-downhill[nz])*beta)/(-np.expm1(-abs(downhill[nz])*beta))
            direct = kernel*boson/kernel.sum(axis=0).max()
            np.testing.assert_allclose(wl*np.exp(-energy*beta)*self.f/(pw+1e-300),
                                       np.repeat(np.sum(wl*np.exp(-energy*beta)*self.f),4),rtol=2e-10)
            self.coeff[t] = wl, pw, ma, pm, direct

    def contrast(self, a, t):
        """Window-relative observable; common scale preserves the two-band contrast ratio."""
        delta = a-a[:,self.tail[t]].mean(axis=1, keepdims=True)
        return delta/np.sqrt(np.mean(delta**2))

    def generator(self, t, p, mode, strength):
        wl, pw, ma, pm, direct = self.coeff[t]
        rad, nr0, amp, ea, _ = p
        gamma = np.exp(rad)*self.cfg["opt"]
        if mode == "Radiative slope":
            gamma = gamma*np.exp(strength*np.linspace(-1.,1.,4))
        nr = np.exp(nr0)+np.exp(amp-ea/(KB*t))
        # Each local reservoir captures only back to its source. Move a fraction
        # of entry to a shared reservoir in the WL candidate.
        mix = strength if mode == "WL" else 0.
        emit = -np.diag(gamma+nr+wl)
        if mode in ("GaN matrix", "GaN loss only"):
            escape = strength*ma
            emit -= np.diag(escape)
            emit += .5*(np.outer(pm, escape) if mode == "GaN matrix" else np.diag(escape))
        if mode == "Direct tunnel":
            emit += strength*(direct-np.diag(direct.sum(axis=0)))
        a = np.block([[emit, .1*np.eye(4)], [np.diag((1-mix)*wl), -.2*np.eye(4)]])
        if mix > 0:
            a = np.block([[a, np.r_[.1*pw, np.zeros(4)][:,None]],
                          [np.r_[mix*wl, np.zeros(4), -.2][None,:]]])
        return a, gamma

    def forward(self, p, mode, strength, cw_t, tr_t):
        raw = []
        traces = {}
        weights = self.weights*np.exp([0., p[4]])[:,None]
        for t in np.union1d(cw_t, tr_t):
            a, gamma = self.generator(t, p, mode, strength)
            if t in cw_t:
                initial = np.r_[self.f, np.zeros(len(a)-4)]
                raw.append(float(gamma@np.linalg.solve(-a, initial)[:4]))
            if t in tr_t:
                pop = OLD["profile"](a, self.f, self.traces[t]["edges0"])
                traces[t] = self.contrast(weights@(gamma[:,None]*pop), t)
        return np.asarray(raw), traces

    def fit(self, mode, ct, tt, fixed=None, warm=None):
        y = np.log10(self.cw[np.isin(self.ct, ct),-1])
        tune = mode != MODES[0] and fixed is None
        lo = np.r_[np.log([1e-6,1e-6,1e-5]),.004,-np.log(100.)]
        hi = np.r_[np.log([.5,.2,5.]),.25,np.log(100.)]
        free_shift = mode == "Radiative slope"
        if tune:
            lo = np.r_[lo, -np.log(3.) if free_shift else 0.]
            hi = np.r_[hi, np.log(3.) if free_shift else np.log1p(LIMITS[mode]/RATE_SCALE[mode])]

        def strength(p):
            if not tune:
                return 0. if fixed is None else fixed
            return p[5] if free_shift else RATE_SCALE[mode]*np.expm1(p[5])

        def residual(p):
            cw, tr = self.forward(p[:5], mode, strength(p), ct, tt)
            c = np.log10(cw)-y
            ts = np.stack([tr[t]-self.data[t] for t in tt])
            return np.r_[(c-c.mean())/np.sqrt(len(c)), ts.ravel()/np.sqrt(ts.size)]

        starts = [np.r_[np.log([.005, .001, .07]), .055, 0.],
                  np.r_[np.log([.002, .006, .25]), .08, -.6]]
        if warm is not None:
            starts.insert(0,np.asarray(warm)[:5])
        if tune:
            starts = [np.r_[s, (lo[-1]+hi[-1])*.5 if i % 2 else lo[-1]+.001]
                      for i,s in enumerate(starts)]
        candidates = [least_squares(residual, np.clip(s, lo, hi), bounds=(lo,hi),
                                   max_nfev=170, ftol=1e-8, diff_step=2e-5) for s in starts]
        best = min(candidates,key=lambda r:r.cost)
        if not best.success:
            raise RuntimeError((mode, ct, best.message))
        pred, _ = self.forward(best.x[:5], mode, strength(best.x), ct, [])
        scale = 10**float(np.mean(y-np.log10(pred)))
        return dict(params=best.x[:5].tolist(), strength=float(strength(best.x)), scale=scale,
                    objective=float(2*best.cost), boundary=np.where(
                        (best.x-lo < 1e-5)|(hi-best.x < 1e-5))[0].tolist(),
                    attempts=[float(2*r.cost) for r in candidates])

    def predict(self, mode, fit, ct, tt):
        c, tr = self.forward(np.array(fit["params"]), mode, fit["strength"], ct, tt)
        return c*fit["scale"], tr


def evaluate(comp, modes, splits):
    results = {}
    for m in modes:
        fit = comp.fit(m, comp.ct, comp.tt)
        print(m, "strength", fit["strength"], "objective", fit["objective"], flush=True)
        full_c, full_tr = comp.predict(m, fit, comp.ct, comp.tt)
        pred_c = np.zeros_like(full_c)
        pred_tr = {}
        folds = []
        for hold in splits:
            ct = comp.ct[np.isin(comp.ct, hold)]
            tt = comp.tt[np.isin(comp.tt, hold)]
            r = comp.fit(m,np.setdiff1d(comp.ct,ct),np.setdiff1d(comp.tt,tt))
            c,tr = comp.predict(m,r,ct,tt)
            pred_c[np.isin(comp.ct, ct)] = c
            pred_tr.update(tr)
            folds.append(dict(held_K=hold.tolist(), fit=r))
        assert len(pred_tr)==len(comp.tt) and np.all(pred_c>0.)
        entry = dict(fit=fit, folds=folds, train_cw=full_c, hold_cw=pred_c,
                     train_tr=np.stack([full_tr[t] for t in comp.tt]),
                     hold_tr=np.stack([pred_tr[t] for t in comp.tt]))
        for tag in ("train","hold"):
            cw_error = entry[tag+"_cw"]/comp.cw[:,-1]-1
            tr_error = entry[tag+"_tr"]-np.stack([comp.data[t] for t in comp.tt])
            entry[tag+"_cw_rel"] = cw_error
            entry[tag+"_tr_rmse"] = np.sqrt(np.mean(tr_error**2,axis=(1,2)))
            entry[tag+"_cw_rmse"] = float(np.sqrt(np.mean(cw_error**2)))
            entry[tag+"_tr_median"] = float(np.median(entry[tag+"_tr_rmse"]))
        results[m] = entry
    return results


def profiles(comp, results):
    profiles = {}
    for m in MODES[1:]:
        grid = np.linspace(0, 1, 11) if m == "WL" else np.r_[
            0, np.geomspace(LIMITS[m]/1e5, LIMITS[m], 16)]
        grid = np.unique(np.r_[grid, results[m]["fit"]["strength"]])
        profiles[m] = [comp.fit(m, comp.ct, comp.tt, fixed=float(s),
                               warm=results[m]["fit"]["params"]) for s in grid]
        np.testing.assert_allclose(profiles[m][0]["objective"],
                                   results[MODES[0]]["fit"]["objective"],rtol=3e-5)
        print("profile", m, "done", flush=True)
    return profiles


def draw_scores(comp, results, profiles_):
    fig, ax = plt.subplots(2,3,figsize=(13,7),layout="constrained")
    pos = np.arange(4)
    r = [results[m] for m in MODES]
    ax[0,0].bar(pos,[4]*4,color="#44657e",label="Common kinetics")
    ax[0,0].bar(pos,[2]*4,bottom=4,color="#a9b7c1",label="Shared readout")
    ax[0,0].bar(pos,[0,1,1,1],bottom=6,color="#ca7646",label="Route strength")
    ax[0,0].legend(fontsize=8,frameon=False)
    ax[0,0].set(title="A  Fitted parameters",ylabel="Count",ylim=(0,10.2))
    for k, (key,title) in enumerate((("cw_rmse","CWPL relative RMSE"),("tr_median","TRPL contrast median RMSE"))):
        a = ax[0,k+1]
        fit_bars=a.bar(pos-.19,[100*v["train_"+key] for v in r],.37,color="#a9b7c1",label="Full fit")
        cv_bars=a.bar(pos+.19,[100*v["hold_"+key] for v in r],.37,color="#44657e",label="Held out")
        a.bar_label(fit_bars,fmt="%.2f",fontsize=8,padding=3)
        a.bar_label(cv_bars,fmt="%.2f",fontsize=8,padding=3)
        a.set_ylim(0,1.26*max(cv_bars.datavalues))
        a.set(title=f"{'BC'[k]}  {title}",ylabel="%")
        a.legend(fontsize=8,frameon=False)
    for a in ax[0]:
        a.set_xticks(pos,SHORT[:4])
    for m,c in zip(MODES,COLORS):
        q=results[m]
        ax[1,0].plot(comp.ct,100*q["hold_cw_rel"],".-",color=c,label=m)
        ax[1,1].plot(comp.tt,100*q["hold_tr_rmse"],".-",color=c)
    ax[1,0].axhline(0,color=".6",lw=.8)
    ax[1,0].legend(frameon=False,fontsize=8)
    ax[1,0].set(title="D  Held-out CWPL",xlabel="Temperature (K)",ylabel="Signed error (%)")
    ax[1,1].set(title="E  Held-out TRPL",xlabel="Temperature (K)",ylabel="Contrast RMSE (%)")
    base=results[MODES[0]]["fit"]["objective"]
    for m,c in zip(MODES[1:],COLORS[1:]):
        p=profiles_[m]
        ax[1,2].plot([v["strength"]/LIMITS[m] for v in p],
                     [100*(v["objective"]/base-1) for v in p],".-",color=c,label=m)
    ax[1,2].axhline(0,color=".6",lw=.8)
    ax[1,2].set(xscale="symlog",xlim=(-.00002,1.1),title="F  Strength profile (full data)",
                xlabel="Strength / search ceiling (0 = no transfer)",ylabel="Joint loss change (%)")
    ax[1,2].set_xscale("symlog",linthresh=1e-4)
    ax[1,2].set_yscale("symlog",linthresh=.5)
    ax[1,2].set_yticks([-.5,0,.5,5,50,500],["−0.5","0","0.5","5","50","500"])
    ax[1,2].set_ylim(-.65,650.)
    ax[1,2].legend(frameon=False,fontsize=8)
    fig.suptitle("1541 · Carrier transfer model comparison",fontsize=16)
    save(fig,"01_model_comparison")


def draw_predictions(comp, results):
    fig, ax = plt.subplots(2,4,figsize=(14,6.6),layout="constrained",sharex="col")
    a = ax[0,0]; b=ax[1,0]
    norm = comp.cw[0,-1]
    a.plot(comp.ct,comp.cw[:,-1]/norm,"ko",label="Measured",ms=4)
    b.plot(comp.ct,comp.cw[:,-1]/norm,"ko",ms=4)
    styles=("-","--",":","-.")
    for i,m in enumerate(MODES):
        a.plot(comp.ct,results[m]["train_cw"]/norm,styles[i],c=COLORS[i],label=m)
        b.plot(comp.ct,results[m]["hold_cw"]/norm,styles[i],c=COLORS[i])
    a.set(yscale="log",title="CWPL | all-temperature fit",ylabel="Intensity / measured 25 K")
    b.set(yscale="log",title="CWPL | held-out prediction",xlabel="Temperature (K)",
          ylabel="Intensity / measured 25 K",ylim=a.get_ylim())
    a.legend(frameon=False,fontsize=8)
    shown=(50,150,300)
    shown_values=np.concatenate([np.ravel(comp.data[t]) for t in shown]+[
        np.ravel(results[m]["hold_tr"][list(comp.tt).index(t)]) for t in shown for m in MODES])
    y_min,y_max=float(shown_values.min()),float(shown_values.max())
    pad=.04*(y_max-y_min)
    for j,t in enumerate(shown,1):
        idx = list(comp.tt).index(t)
        for band in range(2):
            a=ax[band,j]
            time=comp.traces[t]["tfit"]
            a.plot(time,comp.data[t][band],c=".65",lw=1.25)
            for i,m in enumerate(MODES):
                a.plot(time,results[m]["hold_tr"][idx,band],styles[i],c=COLORS[i],lw=1.2)
            a.axhline(0,c=".75",lw=.7)
            a.set(title=f"{t} K | {'505–525' if band==0 else '545–575'} nm",
                  ylim=(y_min-pad,y_max+pad),xlim=(10,400))
            if band==1:
                a.set_xlabel("Time after V maximum (ns)")
        ax[0,1].set_ylabel("Normalized count contrast")
        ax[1,1].set_ylabel("Normalized count contrast")
    fig.suptitle("1541 · Measured and predicted CWPL / held-out TRPL (gray = measured)",fontsize=15)
    save(fig,"02_prediction")

    n=len(comp.tt)
    fig, ax = plt.subplots(4,5,figsize=(14,9),layout="constrained",sharey=True)
    for i,t in enumerate(comp.tt):
        time=comp.traces[t]["tfit"]
        for band in range(2):
            a=ax[2*(i//5)+band,i%5]
            a.plot(time,comp.data[t][band],c=".62",lw=1.1)
            for j,m in enumerate(MODES):
                a.plot(time,results[m]["hold_tr"][i,band],styles[j],c=COLORS[j],lw=1)
            a.set(title=f"{t} K | {'short' if band==0 else 'long'}",xlim=(10,400))
            if i%5==0:
                a.set_ylabel("Count contrast")
            if i>=5 and band==1:
                a.set_xlabel("Time after V max (ns)")
    assert n==10
    fig.suptitle("Held-out TRPL · all ten temperatures · same scale in both bands")
    save(fig,"03_all_trpl")


def diagnostics(comp, rows, b, routes, dots, pairs, kernel, arrays):
    fig, ax = plt.subplots(2,2,figsize=(11,7.8),layout="constrained")
    r = comp.traces[50]
    a=ax[0,0]
    im=a.pcolormesh(r["wave"],r["time"],r["raw"],shading="auto",cmap="magma")
    fig.colorbar(im,ax=a,label="Raw counts / pixel")
    for lo,hi in OLD["BANDS"]:
        a.axvspan(lo,hi,alpha=.26,color="cyan")
    a.axhspan(r["time"][r["fit_rows"]][0],r["time"][r["fit_rows"]][-1],alpha=.17,color="white")
    a.set(title="A  50 K original image and selected windows",xlabel="Wavelength (nm)",ylabel="Stored time (ns)")
    a=ax[0,1]
    a.plot(r["time"],r["v"],lw=1)
    a.scatter(r["time"][r["ref"]],r["v"][r["ref"]],s=9,c="#a83b36")
    a.axvspan(950,990,color="#a83b36",alpha=.15)
    a.set(title=f"B  V baseline: mean / {len(r['wave'])} = {r['scalar']:.2f} counts/pixel",
          xlabel="Stored time (ns)",ylabel="All-wavelength sum")
    a=ax[1,0]
    for band,c in enumerate(COLORS[1:3]):
        a.plot(r["time_rel"],r["raw"][...,r["masks"][band]].sum(axis=1),":",color=c)
        a.plot(r["time_rel"],r["all_bands"][band],color=c,label=OLD["BT"][band])
    a.axvspan(10,400,color=".6",alpha=.14)
    a.axvspan(350,400,color="#a83b36",alpha=.22)
    a.legend(frameon=False,fontsize=8)
    a.set(title="C  Band sums: raw dotted, scalar corrected solid",xlim=(-70,510),
          xlabel="Time after V maximum (ns)",ylabel="Counts")
    a=ax[1,1]
    for band,c in enumerate(COLORS[1:3]):
        a.plot(r["tfit"],comp.data[50][band],color=c)
    a.axvspan(350,400,color="#a83b36",alpha=.22,label="Contrast reference")
    a.set(title="D  Late-window contrast, one scale for both bands",
          xlabel="Time after V maximum (ns)",ylabel="Normalized count contrast")
    a.legend(frameon=False)
    save(fig,"04_observation_processing")

    fig,ax=plt.subplots(2,2,figsize=(11,7.8),layout="constrained")
    for i,entry in enumerate(routes):
        a=ax[0,0]
        for label,path in entry["paths"].items():
            xyz=np.array(path["xyz_nm"])
            d=np.r_[0,np.cumsum(np.linalg.norm(np.diff(xyz,axis=0),axis=1))]
            a.plot(d,1000*np.asarray(path["ec_minus_e_eV"]),"-" if label=="lateral" else "--",
                   color=COLORS[i],label=f"Bin {i+1}" if label=="lateral" else None)
    a.set(title="A  From QD: lateral solid, upper cap dashed",xlabel="Path length (nm)",
          ylabel="Conduction band − QD level (meV)")
    a.legend(frameon=False,ncol=2)
    name=rows[0]["case"]; a=ax[0,1]
    x,z=[arrays[f"{name}/{u}"] for u in ("x","z")]
    im=a.pcolormesh(x,z,arrays[f"{name}/ec_y0_relative"]*1000,shading="auto",cmap="viridis")
    for label,path in routes[0]["paths"].items():
        xyz=np.asarray(path["xyz_nm"])
        a.plot(xyz[:,0],xyz[:,2],".-",ms=3,label=label)
    a.set(title="B  Bin 1 path projections on central band map",xlabel="x (nm)",ylabel="z (nm)")
    a.set_ylim(18,26)
    a.legend(frameon=False)
    fig.colorbar(im,ax=a,label="E$_c$ − E$_{QD}$ (meV)")
    a=ax[1,0]; binx=np.arange(1,5)
    a.plot(binx,1000*comp.cfg["gap"],"o-",label="Local WL reference")
    a.plot(binx,1000*b[:,0],"^--",label="Upper cap")
    a.plot(binx,1000*b[:,1],"s--",label="Lateral GaN")
    a.set(title="C  Thermal energy inputs (25 K)",ylabel="meV",xlabel="TEM size bin",xticks=binx)
    a.legend(frameon=False,fontsize=8)
    a=ax[1,1]
    im=a.imshow(np.log10(np.maximum(kernel,1e-22)),cmap="magma",vmin=-22,vmax=0)
    a.set(title=f"D  Direct path proxy · {len(pairs)} projected pairs",
          xlabel="Source bin",ylabel="Destination bin",xticks=range(4),yticks=range(4),
          xticklabels=binx,yticklabels=binx)
    fig.colorbar(im,ax=a,label="log$_{10}$ pair attenuation / source count (floor −22)")
    save(fig,"05_physical_inputs")

    from PIL import Image
    images=sorted({p["image"] for p in pairs})
    fig,ax=plt.subplots(int(np.ceil(len(images)/3)),3,figsize=(12,3.6*np.ceil(len(images)/3)),
                        layout="constrained",squeeze=False)
    sources={}
    for a in ax.flat:
        a.set_axis_off()
    for a,name in zip(ax.flat,images):
        source=TIF_ROOT/name
        group=[d for d in dots if d["image"]==name]
        by_line={d["line"]:d for d in group}
        if source.is_file():
            with Image.open(source) as img:
                w,h=img.size
                img.thumbnail((720,720))
                a.imshow(np.asarray(img),cmap="gray",extent=(0,w,h,0))
            sources[str(source)] = OLD["sha"](source)
        else:
            a.invert_yaxis()
        for p in pairs:
            if p["image"]==name:
                ds=[by_line[p[q]] for q in ("a","b")]
                a.plot([d["x0_px"] for d in ds],[d["ybase_px"] for d in ds],".-",c="#40d2d3",lw=1)
        for d in group:
            a.text(d["x0_px"],d["ybase_px"],str(d["bin"]),c="yellow",fontsize=8)
        a.set_title(name.replace("_BM-Ceta.tif",""),fontsize=9)
    fig.suptitle("1541 TEM · projected pair candidates on original images · labels are size bins")
    save(fig,"06_tem_pair_audit")
    return sources


def main():
    (OUT/"visualize").mkdir(exist_ok=True)
    ctx=OLD["inputs"]()
    manifest, _, rows, counts, _, cw, meta, archive, traces = ctx
    arrays=dict(cw_source=cw)
    energy,b,routes=barriers(manifest,rows,arrays)
    dots,pairs,kernel=projected_pairs(manifest,b,rows)
    comp=Comparison(ctx,energy,b.min(axis=1),kernel)
    splits=[comp.temp[i::3] for i in range(3)]
    results=evaluate(comp,MODES+CONTROLS,splits)
    shapes=profiles(comp,results)
    alternate={}
    for label, trial, fold in (
        ("block_holdout",comp,np.array_split(comp.temp,3)),
        ("optical_plus_57meV",Comparison(ctx,energy,b.min(axis=1),kernel,photon_shift=.0573),splits),
        ("lateral_only",Comparison(ctx,energy,b[:,1],kernel),splits),
        ("narrower_pairs",Comparison(ctx,energy,b.min(axis=1),
                                     projected_pairs(manifest,b,rows,tolerance=1.)[2]),splits),
    ):
        print("Sensitivity",label,flush=True)
        alternate[label]=evaluate(trial,MODES,fold)
    draw_scores(comp,results,shapes)
    draw_predictions(comp,results)
    images=diagnostics(comp,rows,b,routes,dots,pairs,kernel,arrays)
    arrays.update(temp_cw=comp.ct,temp_trpl=comp.tt,direct_kernel=kernel,
                  matrix_barriers_eV=b,aligned_electron_eV=energy,band_weights=comp.weights)
    for t,r in traces.items():
        for k,v in r.items():
            arrays[f"TRPL/{t}/{k}"]=v
        arrays[f"TRPL/{t}/contrast"]=comp.data[t]
        arrays[f"TRPL/{t}/contrast_reference_mask"]=comp.tail[t]
    for label,group in {"main":results,**alternate}.items():
        for m,r in group.items():
            for k,v in list(r.items()):
                if isinstance(v,np.ndarray):
                    arrays[f"{label}/{m}/{k}"]=r.pop(k)
    material=OLD["TEM"].with_name("params_snapshot.csv")
    assert OLD["sha"](material)==manifest["params_sha256"]
    source_hashes={str(p.relative_to(ROOT)): OLD["sha"](p) for p in
                   (PREVIOUS, READER, OLD["LEVELS"], OLD["TEM"], material,
                    OLD["PL0"]/"plot_data.npz",OLD["PL0"]/"summary.json")}
    summary=dict(cwpl_source=meta,trpl_source=archive["trpl"],inputs_sha256=source_hashes,
                 TEM_source=manifest["TEM_path"],TEM_sha256=manifest["TEM_sha256"],
                 counts_by_group_bin=counts.tolist(),TEM_image_sources=images,TEM_dots=dots,
                 TEM_pairs=pairs,matrix_paths=routes,config=dict(
                     temperature_folds=[s.tolist() for s in splits],
                     dynamics=["log(rad scale)","log(nr floor)","log(nr amplitude)","nr E_a (eV)"],
                     readout=["log(TRPL long/short response)","CWPL log-intercept"],
                     added_strength_bounds=LIMITS, fixed=dict(WL_attempt_ns_inv=1000,
                     WL_capture_ns_inv=.1,WL_loss_ns_inv=.1,matrix_return_probability=.5,
                     spectrum_sigma_eV=.06,TEM_base_tolerance_nm=2.,TRPL_contrast_reference_ns=[350,400]),
                     exponent_temperature="25 K energy inputs held fixed",
                     TRPL_relative_window_ns=[10,400], TRPL_bands_nm=OLD["BANDS"]),
                 results=results,sensitivities=alternate,profiles=shapes)
    np.savez_compressed(OUT/"plot_data.npz",**arrays)
    (OUT/"summary.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False,allow_nan=False)+"\n")
    print("Saved results",flush=True)


if __name__=="__main__":
    main()
