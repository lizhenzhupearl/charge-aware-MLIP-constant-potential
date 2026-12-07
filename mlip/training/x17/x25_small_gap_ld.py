"""Dipole audit (EXPERIMENTS 2026-11-10), evaluation only.
(a) planar code vs Coulomb module: potential at a zero-charge ghost site in mid-vacuum, random monopoles / dipoles.
(b) planar-integrated induced Q (DFT definition: between gap midplanes) vs sum of monopoles, trained models.
(c) share of the charge-sheet offset delta carried by dipoles (delta with the induced dipoles set to zero).
Usage: python x17_dipole_audit.py c2|pn state.pt [state.pt ...]"""
import json, os, sys
import numpy as np, torch
from ase import Atoms
from ase.io import read
from x17_common import build
import x17_eval as EV
SYS, STATES = sys.argv[1], sys.argv[2:]
args, device, model, _, _ = build(seed=2026101902, order=2, r_max=float(os.environ.get("X17_RMAX", 7.5)))
cm = EV.cm


def line_density(atoms, q, d, nz=8000):
    c = atoms.cell.lengths()[2]; z = np.arange(nz) * c / nz; zz = atoms.positions[:, 2] % c; n = np.zeros(nz)
    for zi, qi, di in zip(zz, q, d):
        for k in (-1, 0, 1):
            u = z - zi - k * c; g = np.exp(-0.5 * (u / EV.SIG) ** 2) / (np.sqrt(2 * np.pi) * EV.SIG)
            n += qi * g + di * (u / EV.SIG ** 2) * g
    return z, n                                                     # e per A (positive = positive charge)


def planar_Q(atoms, iscat, dq, dd):
    c = atoms.cell.lengths()[2]; zz = atoms.positions[:, 2] % c
    zc, za = cm(zz[iscat], c), cm(zz[~iscat], c); rel = lambda v, z0: (v - z0 + c / 2) % c - c / 2
    rc, ra = rel(zz[iscat], zc), rel(zz[~iscat], za)
    g_up = ((za + ra.min()) - (zc + rc.max())) % c; g_dn = ((zc + rc.min()) - (za + ra.max())) % c
    lo, hi = rc.min() - g_dn / 2, rc.max() + g_up / 2             # cation region relative to zc
    z, n = line_density(atoms, dq, dd); r = rel(z, zc); m = (r >= lo) & (r < hi)
    return float(n[m].sum() * c / len(z)), g_up, g_dn


def ghost_test():
    if SYS == "c2":
        raw = json.load(open(os.path.join(os.environ["X17C2_DIR"], "c2_raw.json")))["data/ref_isoAl_D15"]
        at = Atoms(raw["symbols"], positions=raw["positions"], cell=raw["cell"], pbc=True)
    else:
        st = read(f"{EV.RAW}/X2_physics_probe/LaFeAsO/D+30.00/POSCAR"); at = st[[i for i, s in enumerate(st.get_chemical_symbols()) if s in ("La", "O")]]
    c = at.cell.lengths()[2]; A = np.linalg.norm(np.cross(at.cell[0], at.cell[1])); zc = cm(at.positions[:, 2] % c, c); n = len(at)
    rng = np.random.default_rng(1); q0 = rng.normal(0, 0.1, n); P0 = rng.normal(0, 0.1, (n, 3))       # P0 columns: (y, z, x) coefficients
    zg = [(zc + c / 2 + s) % c for s in (-3.0, 0.0, 3.0)]
    gpos = np.array([0.31 * at.cell[0] + 0.67 * at.cell[1] + np.array([0, 0, z]) for z in zg])
    pos = torch.tensor(np.vstack([at.positions, gpos]), dtype=torch.float64, device=device)
    cell = torch.tensor(np.array(at.cell), dtype=torch.float64, device=device); pbc = torch.tensor([True, True, True], device=device)
    print(f"(a) ghost test, {at.get_chemical_formula()} c = {c:.2f} A, ghosts at slab centre + c/2 + (-3, 0, +3) A; potentials in V")
    for name, q, P in (("monopoles (sum 0)", q0 - q0.mean(), 0 * P0), ("monopoles (net charge)", q0 - q0.mean() + 0.3 / n, 0 * P0),
                       ("p_z only (index 2)", 0 * q0, P0 * [0, 1, 0]), ("in-plane p only (indices 1, 3)", 0 * q0, P0 * [1, 0, 1]), ("all", q0, P0)):
        x = np.zeros((n + 3, 4)); x[:n, 0] = q; x[:n, 1:] = P
        xt = torch.tensor(x, dtype=torch.float64, device=device, requires_grad=True)
        v = torch.autograd.grad(model.coulomb_graph(xt, pos, cell, pbc).sum(), xt)[0][n:, 0].cpu().numpy()
        z, phi = EV.planar_phi(at, q, P[:, 1]); dzg = c / len(z); ref = []
        for z0 in zg:                                               # Gaussian average of the planar potential (ghost is a sigma Gaussian)
            u = (z - z0 + c / 2) % c - c / 2; w = np.exp(-0.5 * (u / EV.SIG) ** 2); ref.append(float((phi * w).sum() / w.sum()))
        print(f"    {name:32s} module {np.round(v, 5)}  planar {np.round(ref, 5)}  max|diff| {np.abs(v - np.array(ref)).max():.2e}")


if not os.environ.get("NO_GHOST"): ghost_test()
ALL = {}; LD = {}
for S in STATES:
    model.load_state_dict(torch.load(S, map_location=device)); model.eval()
    print("==", S)
    if SYS == "c2":
        import x17c2_eval as EV2
        raw = json.load(open(os.path.join(EV2.DIR, "c2_raw.json"))); raw = {k[5:]: v for k, v in raw.items() if "error" not in v}
        an = {s["D"]: s for s in json.load(open(os.path.join(EV2.DIR, "C2_dft_analysis.json")))["stacks"]}
        cases = [("AlPt", D, Atoms(raw[f"ref_stack_D{D}"]["symbols"], positions=raw[f"ref_stack_D{D}"]["positions"], cell=raw[f"ref_stack_D{D}"]["cell"], pbc=True),
                  an[D]["Q"], an[D]["delta"]) for D in (6, 8, 10, 12, 15, 18, 20, 25)]
        run = lambda a: EV2.run_q(model, device, a)
    else:
        cases = [(comp, D, read(f"{EV.RAW}/X2_physics_probe/{comp}/D{D:+06.2f}/POSCAR"), EV.QIND[comp].get(D, float("nan")), EV.DIND[comp].get(D, float("nan"))) for comp in EV.CAT for D in (0, 2, 3, 4, 6)]
        run = lambda a: EV.run(model, device, a)
    print("   comp D | sum q | planar Q | planar/sum | sum/DFT | planar/DFT | delta full (DFT) | delta, induced dipoles off | dipole share of delta")
    for comp, D, st, Qd, dd_dft in cases:
        iscat = np.array([x in EV.CAT[comp] for x in st.get_chemical_symbols()]); ic, ia = np.where(iscat)[0], np.where(~iscat)[0]
        rs, rc, ra = run(st), run(st[list(ic)]), run(st[list(ia)])
        dq, dd = rs["q"].copy(), rs["dz"].copy(); dq[ic] -= rc["q"]; dd[ic] -= rc["dz"]; dq[ia] -= ra["q"]; dd[ia] -= ra["dz"]
        Qs = float(dq[ic].sum()); Qp, gu, gd = planar_Q(st, iscat, dq, dd)
        zl, nl = line_density(st, dq, dd, nz=4000); LD[f"{S}|{comp}|{D}"] = nl.astype(np.float32)
        _, _, _, de = EV.gap_and_delta(st, comp, dq, dd); _, _, _, de0 = EV.gap_and_delta(st, comp, dq, 0 * dd)
        ALL.setdefault(S, []).append(dict(comp=comp, D=D, Q_sum=Qs, Q_planar=Qp, Q_dft=Qd, delta=de, delta_dft=dd_dft, delta_nodip=de0, max_dd=float(np.abs(dd).max())))
        print(f"   {comp} {D:2d} | {Qs:+.4f} | {Qp:+.4f} | {Qp / Qs:.3f} | {Qs / Qd:.3f} | {Qp / Qd:.3f} | {de:.2f} ({dd_dft:.2f}) | {de0:.2f} | {(de - de0) / de:.2f}"
              f"   max|dd| {np.abs(dd).max():.3f} eA  gaps {gu:.2f}/{gd:.2f}")
np.savez_compressed("x25_linedens.npz", **LD)
if os.environ.get("OUT"): json.dump(ALL, open(os.environ["OUT"], "w"), indent=1)
