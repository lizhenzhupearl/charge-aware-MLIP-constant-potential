"""C2 DFT analysis (protocol mlip/C2_metal_slabs_protocol.md §3; EXPERIMENTS C2 pre-registration):
Q_ind and delta_ind from drho (X4 method), capacitor identity Q(g - delta)/(2 eps0 A) vs dmu_iso, E_int decomposition
(-1/2 Q dmu vs remainder) with cross-gap distances, B2 checks for the charged slabs (Janak trapezoid, dmu_iso from W(0)).
Inputs: planar_data/ (planar_data.sh), data/<dir>/POSCAR + OUTCAR TOTEN (in planar_data/*.toten)."""
import json, os, re
import numpy as np
from ase.io import read
from ase.neighborlist import neighbor_list
H = os.path.dirname(os.path.abspath(__file__)); P = os.path.join(H, "planar_data"); EPS0 = 5.5263494e-3
cm = lambda v, c: (np.angle(np.mean(np.exp(2j * np.pi * v / c))) / (2 * np.pi) * c) % c
tagof = lambda d: d.replace("/", "_")


def load(d):
    t = tagof(d); V = np.loadtxt(f"{P}/{t}.V"); rho = np.loadtxt(f"{P}/{t}.rho")
    c = float(re.search(r"c=([\d.]+)", open(f"{P}/{t}.V").readline()).group(1))
    ef = float(open(f"{P}/{t}.efermi").read().split()[2]); E = float(open(f"{P}/{t}.toten").read().split()[4])
    return V, rho, c, ef, E


def W(d):
    V, rho, c, ef, E = load(d); at = read(f"{H}/{d}/POSCAR"); z = np.arange(len(V)) * c / len(V)
    return ef - float(np.interp((cm(at.positions[:, 2] % c, c) + c / 2) % c, z, V, period=c)), ef, E


res = {"stacks": [], "charged": {}}
dmu_iso = W("data/ref_isoAl_D30")[0] - W("data/ref_isoPt_D30")[0]
for D in (2, 3, 4, 6, 8, 10, 12, 15, 18, 20, 25):          # D30 stack dropped (EXPERIMENTS 2026-10-27)
    s, a, p = f"data/ref_stack_D{D}", f"data/ref_isoAl_D{D}", f"data/ref_isoPt_D{D}"
    Vs, rs, c, efs, Es = load(s); ra, Ea = load(a)[1], load(a)[4]; rp, Ep = load(p)[1], load(p)[4]
    st = read(f"{H}/{s}/POSCAR"); A = np.linalg.norm(np.cross(st.cell[0], st.cell[1])); nz = len(rs); dz = c / nz; z = np.arange(nz) * dz
    dl = (rs - ra - rp) / c                                         # induced electron line density (e/A)
    zz = st.positions[:, 2] % c; sym = np.array(st.get_chemical_symbols()); zal, zpt = cm(zz[sym == "Al"], c), cm(zz[sym == "Pt"], c)
    def span(m, z0):
        d_ = (zz[m] - z0 + c / 2) % c - c / 2; return d_.min(), d_.max()
    al_lo, al_hi = span(sym == "Al", zal); pt_lo, pt_hi = span(sym == "Pt", zpt)
    out = []
    for side in (+1, -1):                                           # two gaps (as analyze_x4)
        if side == +1: e_al = zal + al_hi; g = ((zpt + pt_lo) - e_al) % c
        else: e_al = zal + al_lo; g = (e_al - (zpt + pt_hi)) % c
        zmid = (e_al + side * g / 2) % c
        def seg(z0, z1, sgn):
            L = ((z1 - z0) * sgn) % c; t = np.arange(0, L, dz); y = np.interp((z0 + sgn * t) % c, np.r_[z, c], np.r_[dl, dl[0]])
            return -float(np.sum(y) * dz), float(np.sum(t * y) / np.sum(y)), L
        qa, cena, La = seg(zal, zmid, side); qp, cenp, Lp = seg(zpt, zmid, -side)
        out.append(dict(g=g, q=qa, geff=(La - cena) + (Lp - cenp)))
    g = np.mean([o["g"] for o in out]); Q = sum(o["q"] for o in out); geff = np.mean([o["geff"] for o in out]); delta = g - geff
    ident = Q * (g - delta) / (2 * EPS0 * A)
    Eint = 1000 * (Es - Ea - Ep); ct = -0.5 * Q * dmu_iso * 1000
    i, j, dd = neighbor_list("ijd", st, 12.0); m = sym[i] != sym[j]; dmin = float(dd[m].min()) if m.any() else float("nan")
    res["stacks"].append(dict(D=D, g=g, Q=Q, delta=delta, identity_dmu=ident, identity_ratio=ident / dmu_iso, Eint=Eint, ct=ct, rem=Eint - ct, dmin=dmin, A=A))
    print(f"D{D:2d} g {g:5.2f}  Q {Q:+.4f}  delta {delta:5.2f}  identity/dmu {ident / dmu_iso:.3f}  E_int {Eint:8.1f}  -1/2 Q dmu {ct:7.1f}  rem {Eint - ct:7.1f}  dmin {dmin:.2f}")
print(f"dmu_iso (W_Al - W_Pt, D30 cells) = {dmu_iso:.4f} eV")
for el in ("Al", "Pt"):
    rows = [(0.0,) + W(f"data/ref_iso{el}_D30")] + [(q,) + W(f"data/chg_iso{el}_q{q:+.2f}") for q in (-0.15, -0.05, 0.05, 0.15, 0.30)]
    rows.sort(); dev = [1000 * ((b[3] - a[3]) / (b[0] - a[0]) + 0.5 * (a[2] + b[2])) for a, b in zip(rows[:-1], rows[1:])]
    res["charged"][el] = dict(q=[r[0] for r in rows], W=[r[1] for r in rows], janak_meV=dev)
    print(f"{el}: W(q) {[round(r[1], 3) for r in rows]}  Janak trapezoid (meV) {[round(x) for x in dev]}")
res["dmu_iso"] = dmu_iso
json.dump(res, open(os.path.join(H, "C2_dft_analysis.json"), "w"), indent=1)
