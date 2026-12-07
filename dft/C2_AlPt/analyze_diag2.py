"""C2 diagnostics round 2 (EXPERIMENTS 'Round 2 ... PRE-REGISTRATION'): E_int remainder at D15 for (c1) ENCUT 600 and
(c2) 7-layer slabs, each with its own Q (drho, gap-midplane cut, as analyze_C2.py) and dmu_iso = W_Al - W_Pt of its own slabs.
Production D15 (ENCUT 400, 5 layers) recomputed the same way, with dmu_iso from its own D15-cell slabs, as the baseline."""
import json, os, re
import numpy as np
from ase.io import read
H = os.path.dirname(os.path.abspath(__file__)); EPS0 = 5.5263494e-3
cm = lambda v, c: (np.angle(np.mean(np.exp(2j * np.pi * v / c))) / (2 * np.pi) * c) % c


def load(P, d):
    t = d.replace("/", "_"); V = np.loadtxt(f"{H}/{P}/{t}.V"); rho = np.loadtxt(f"{H}/{P}/{t}.rho")
    c = float(re.search(r"c=([\d.]+)", open(f"{H}/{P}/{t}.V").readline()).group(1))
    ef = float(open(f"{H}/{P}/{t}.efermi").read().split()[2]); E = float(open(f"{H}/{P}/{t}.toten").read().split()[4])
    conv = int(open(f"{H}/{P}/{t}.conv").read()) if os.path.exists(f"{H}/{P}/{t}.conv") else -1
    return V, rho, c, ef, E, conv


def W(P, d):
    V, rho, c, ef, E, _ = load(P, d); at = read(f"{H}/{d}/POSCAR"); z = np.arange(len(V)) * c / len(V)
    return ef - float(np.interp((cm(at.positions[:, 2] % c, c) + c / 2) % c, z, V, period=c))


def triple(P, s, a, p):
    Vs, rs, c, efs, Es, cs = load(P, s); _, ra, _, _, Ea, ca = load(P, a); _, rp, _, _, Ep, cp = load(P, p)
    dmu = W(P, a) - W(P, p)
    st = read(f"{H}/{s}/POSCAR"); A = np.linalg.norm(np.cross(st.cell[0], st.cell[1])); nz = len(rs); dz = c / nz; z = np.arange(nz) * dz
    dl = (rs - ra - rp) / c
    zz = st.positions[:, 2] % c; sym = np.array(st.get_chemical_symbols()); zal, zpt = cm(zz[sym == "Al"], c), cm(zz[sym == "Pt"], c)
    def span(m, z0):
        d_ = (zz[m] - z0 + c / 2) % c - c / 2; return d_.min(), d_.max()
    al_lo, al_hi = span(sym == "Al", zal); pt_lo, pt_hi = span(sym == "Pt", zpt)
    out = []
    for side in (+1, -1):
        if side == +1: e_al = zal + al_hi; g = ((zpt + pt_lo) - e_al) % c
        else: e_al = zal + al_lo; g = (e_al - (zpt + pt_hi)) % c
        zmid = (e_al + side * g / 2) % c
        def seg(z0, z1, sgn):
            L = ((z1 - z0) * sgn) % c; t = np.arange(0, L, dz); y = np.interp((z0 + sgn * t) % c, np.r_[z, c], np.r_[dl, dl[0]])
            return -float(np.sum(y) * dz), float(np.sum(t * y) / np.sum(y)), L
        qa, cena, La = seg(zal, zmid, side); qp, cenp, Lp = seg(zpt, zmid, -side)
        out.append(dict(g=g, q=qa, geff=(La - cena) + (Lp - cenp)))
    g = np.mean([o["g"] for o in out]); Q = sum(o["q"] for o in out); delta = g - np.mean([o["geff"] for o in out])
    Eint = 1000 * (Es - Ea - Ep); ct = -0.5 * Q * dmu * 1000
    return dict(g=g, Q=Q, delta=delta, dmu=dmu, ident=Q * (g - delta) / (2 * EPS0 * A) / dmu, Eint=Eint, ct=ct, rem=Eint - ct,
                conv=[cs, ca, cp])


res = {"prod_D15": triple("planar_data", "data/ref_stack_D15", "data/ref_isoAl_D15", "data/ref_isoPt_D15")}
for t in ("e600", "l7"):
    res[t] = triple("planar_diag2", f"diag/{t}_stack_D15", f"diag/{t}_isoAl_D15", f"diag/{t}_isoPt_D15")
for k, r in res.items():
    print(f"{k:9s} g {r['g']:.2f} Q {r['Q']:.4f} delta {r['delta']:.2f} dmu_iso {r['dmu']:.4f} identity {r['ident']:.3f} "
          f"E_int {r['Eint']:6.1f} -1/2Qdmu {r['ct']:6.1f} rem {r['rem']:+5.1f} conv {r['conv']}")
json.dump(res, open(f"{H}/C2_diag2.json", "w"), indent=1)
