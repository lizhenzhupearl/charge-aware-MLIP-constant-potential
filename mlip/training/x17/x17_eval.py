"""Shared X17 evaluation (from x17_fit.py, unchanged methods): Q, delta (eval_r1 planar method), E_int vs DFT, Delta mu
at D 6-30 for both compounds, plus the x17_shape drift of the induced pattern per unit Q."""
import re
import numpy as np
import mace.data, mace_scf.data
from mace.tools import AtomicNumberTable, torch_geometric
from ase.io import read

# ------------------------------------------------------------------ evaluation at all gaps (eval_r1 geometry and methods)
import os as _os
EPS0, SIG = 5.5263494e-3, float(_os.environ.get("X17_SIGMA", "1.5"))
CAT = {"LaFeAsO": ("La", "O"), "CaFeAsF": ("Ca", "F")}
DMU = {"LaFeAsO": 1.589, "CaFeAsF": 1.255}
QIND = {"LaFeAsO": {6: .279, 8: .215, 10: .168, 12: .136, 15: .104, 18: .083, 20: .073, 25: .056, 30: .045},
        "CaFeAsF": {6: .206, 8: .154, 10: .119, 12: .096, 15: .074, 18: .059, 20: .052, 25: .040, 30: .032}}
DIND = {"LaFeAsO": {6: 2.65, 8: 3.16, 10: 3.44, 12: 3.65, 15: 3.87, 18: 3.99, 20: 4.02, 25: 4.06, 30: 4.07},
        "CaFeAsF": {6: 2.27, 8: 2.78, 10: 3.06, 12: 3.25, 15: 3.40, 18: 3.46, 20: 3.48, 25: 3.50, 30: 3.51}}
RAW = "/path/to/repo/mlip/training/x15_train/r1/raw"
cm = lambda v, c: (np.angle(np.mean(np.exp(2j * np.pi * v / c))) / (2 * np.pi) * c) % c


def planar_phi(atoms, q, d, nz=8000):
    c = atoms.cell.lengths()[2]; A = np.linalg.norm(np.cross(atoms.cell[0], atoms.cell[1]))
    z = np.arange(nz) * c / nz; zz = atoms.positions[:, 2] % c; n = np.zeros(nz)
    for zi, qi, di in zip(zz, q, d):
        for k in (-1, 0, 1):
            u = z - zi - k * c; g = np.exp(-0.5 * (u / SIG) ** 2) / (np.sqrt(2 * np.pi) * SIG)
            n += qi * g + di * (u / SIG ** 2) * g
    n /= A
    G = 2 * np.pi * np.fft.fftfreq(nz, d=c / nz); nk = np.fft.fft(n); ph = np.zeros_like(nk); ph[1:] = nk[1:] / G[1:] ** 2 / EPS0
    return z, np.real(np.fft.ifft(ph))


def phi_vac(atoms, q, d):
    c = atoms.cell.lengths()[2]; z, phi = planar_phi(atoms, q, d)
    return float(np.interp((cm(atoms.positions[:, 2] % c, c) + c / 2) % c, z, phi))


def gap_and_delta(atoms, comp, dq, dd):
    c = atoms.cell.lengths()[2]; A = np.linalg.norm(np.cross(atoms.cell[0], atoms.cell[1]))
    zz = atoms.positions[:, 2] % c
    iscat = np.array([x in CAT[comp] for x in atoms.get_chemical_symbols()])
    zc, za = cm(zz[iscat], c), cm(zz[~iscat], c); rel = lambda v, z0: (v - z0 + c / 2) % c - c / 2
    rc, ra = rel(zz[iscat], zc), rel(zz[~iscat], za); g = ((za + ra.min()) - (zc + rc.max())) % c
    z, phi = planar_phi(atoms, dq, dd)
    dphi = float(np.interp(zc, z, phi) - np.interp(za, z, phi))
    Q = float(dq[iscat].sum())
    return g, dphi, Q, (g - 2 * EPS0 * A * dphi / Q if abs(Q) > 1e-12 else float("nan"))


def dft_E(d):
    return float(re.findall(r"free  energy   TOTEN\s+=\s+([-\d.]+)", open(f"{d}/OUTCAR").read())[-1])


def _zt(model):
    return AtomicNumberTable([int(z) for z in model.m.atomic_numbers])
KS = mace.data.KeySpecification()
KS.update(info_keys={"total_charge": "total_charge", "fermi_level": "fermi_level", "external_field": "external_field"},
          arrays_keys={"molID": "molID"})


def run(model, device, a):
    a = a.copy(); a.info.update(total_charge=0.0, fermi_level=0.0, external_field=np.zeros(3))
    a.arrays["molID"] = np.array([0 if s in ("La", "Ca", "O", "F") else 1 for s in a.get_chemical_symbols()])
    d = mace_scf.data.ExtAtomicData.from_config(mace.data.config_from_atoms(a, key_specification=KS), z_table=_zt(model),
                                                 cutoff=float(model.m.r_max), atomic_multipoles_max_l=1, heads=["Default"])
    bd = next(iter(torch_geometric.dataloader.DataLoader(dataset=[d], batch_size=1, shuffle=False))).to(device).to_dict()
    out = model(bd, compute_force=False)
    x = out["density_coefficients"].detach().cpu().numpy()
    return dict(E=float(out["energy"].detach()), q=x[:, 0].copy(), dz=x[:, 2].copy(), mu=float(out["fermi_level"].detach()),
                Ecoul=float(out["electrostatic_energy"].detach()), Esite=float(out["site_energy"].detach()))


def evaluate(model, device, verbose=True):
    model.eval()
    res = {}
    for comp in CAT:
        rows, pats = [], []
        for D in [6, 8, 10, 12, 15, 18, 20, 25, 30]:
            sd = f"{RAW}/X2_physics_probe/{comp}/D{D:+06.2f}"
            st = read(f"{sd}/POSCAR")
            iscat = np.array([x in CAT[comp] for x in st.get_chemical_symbols()]); ic, ia = np.where(iscat)[0], np.where(~iscat)[0]
            rs, rc, ra = run(model, device, st), run(model, device, st[list(ic)]), run(model, device, st[list(ia)])
            dq, dd = rs["q"].copy(), rs["dz"].copy()
            dq[ic] -= rc["q"]; dd[ic] -= rc["dz"]; dq[ia] -= ra["q"]; dd[ia] -= ra["dz"]
            g, dphi, Qind, delta = gap_and_delta(st, comp, dq, dd)
            pats.append((dq.copy(), dd.copy(), float(dq[ic].sum())))
            dmu = (phi_vac(st[list(ic)], rc["q"], rc["dz"]) - rc["mu"]) - (phi_vac(st[list(ia)], ra["q"], ra["dz"]) - ra["mu"])
            Ei = 1000 * (rs["E"] - rc["E"] - ra["E"])
            Ed = 1000 * (dft_E(sd) - dft_E(f"{RAW}/X4_validation/{comp}/D{D:+06.2f}_cation") - dft_E(f"{RAW}/X4_validation/{comp}/D{D:+06.2f}_anion"))
            rows.append(dict(D=D, labelled=D in (6, 8, 10, 15), Q=float(rs["q"][ic].sum()), Q_ratio=float(rs["q"][ic].sum()) / QIND[comp][D],
                             delta=delta, delta_dft=DIND[comp][D], dmu=dmu, dmu_dft=DMU[comp], Eint=Ei, Eint_dft=Ed,
                             Eint_coul=1000 * (rs["Ecoul"] - rc["Ecoul"] - ra["Ecoul"]), Eint_site=1000 * (rs["Esite"] - rc["Esite"] - ra["Esite"])))
        res[comp] = rows
        pat = {}
        for r, (dq_, dd_, Q_) in zip(rows, pats):
            pat[r["D"]] = (dq_ / Q_, dd_ / Q_)
        for r in rows:
            r["shape_drift_q"] = float(np.abs(pat[r["D"]][0] - pat[30][0]).max())
            r["shape_drift_pz"] = float(np.abs(pat[r["D"]][1] - pat[30][1]).max())
        if verbose: print(f"== {comp} (L = labelled for M2/E) | D | Q/Qind | delta (DFT) | E_int model / DFT (rel) | coul / site | dmu (DFT {DMU[comp]}) | shape drift q, pz per unit Q")
        for r in rows if verbose else []:
            print(f"  {'L' if r['labelled'] else ' '}{r['D']:3d} | {r['Q_ratio']:.3f} | {r['delta']:.2f} ({r['delta_dft']}) | "
                  f"{r['Eint']:8.1f} / {r['Eint_dft']:8.1f} ({(r['Eint'] - r['Eint_dft']) / abs(r['Eint_dft']):+.2f}) | "
                  f"{r['Eint_coul']:7.1f} / {r['Eint_site']:7.1f} | {r['dmu']:.3f} | {r['shape_drift_q']:.1e} {r['shape_drift_pz']:.1e}")
    return res
