"""X24 data checks (EXPERIMENTS "X24"), on planar averages fetched from the batch job planar_x24.pbs.
Per compound: (1) induced charge Q between gap midplanes (X4 definition: q in the cation half, both gaps summed), delta_ind from the
induced-charge centroids, capacitor test dphi = Q (g - delta)/(2 eps0 A) against dmu_iso; (2) dmu_iso = mu_cat - mu_an from the
isolated layers in the same cell (mu = E_F - mean V in the vacuum); (3) labels: mu(q) linearity, Janak check, and for every charged
state the fraction of the added electrons within +-4 A of the layer centre. Layers by atom index (1-8 cation, 9-16 anion)."""
import os, re, json, glob, numpy as np
from ase.io import read
H = os.path.dirname(os.path.abspath(__file__)); X = os.path.join(H, ".."); P = os.path.join(X, "planar")
COMPS = ["Bi2O2_Cr2As2", "Bi2O2_Fe2Bi2", "Pb2F2_Ni2As2", "Pb2F2_Cr2Si2", "Y2O2_Co2As2", "La2O2_Pd2As2"]
X23 = {"Bi2O2_Cr2As2": 1.84, "Bi2O2_Fe2Bi2": 0.88, "Pb2F2_Ni2As2": 1.78, "Pb2F2_Cr2Si2": 1.99, "Y2O2_Co2As2": 0.85, "La2O2_Pd2As2": 1.08}
DS = [6, 8, 10, 12, 15, 18, 20, 25, 30]
def load(fn):
    l = open(fn).read().split("\n"); return float(l[0].split("c=")[1].split()[0]), np.array([float(x) for x in l[1:] if x.strip()])
def ef(fn):
    s = open(fn).read().strip(); return float(s.split(":")[1].split()[0]) if s else np.nan
def toten(fn):
    s = open(fn).read().strip(); return float(s.split("=")[1].split()[0]) if s else np.nan
def cm(zz, c): return (np.angle(np.mean(np.exp(2j * np.pi * zz / c))) / (2 * np.pi) * c) % c
def mu_layer(tag, pos):
    c, V = load(f"{P}/{tag}.V"); nz = len(V); z = np.arange(nz) * c / nz; zz = pos % c
    dist = np.min(np.abs((z[:, None] - zz[None, :] + c / 2) % c - c / 2), axis=1); far = dist >= dist.max() - 0.5
    return ef(f"{P}/{tag}.efermi") - V[far].mean(), float(np.ptp(V[far]))
out = {}
for comp in COMPS:
    res = {"stack": [], "labels": {}}
    for D in DS:
        tg = f"{comp}_scan_D+{D:02d}.00"; tc = f"{comp}_ref_D+{D:02d}.00_cation"; ta = f"{comp}_ref_D+{D:02d}.00_anion"
        if not all(os.path.exists(f"{P}/{t}.rho") and os.path.getsize(f"{P}/{t}.rho") > 200 for t in (tg, tc, ta)) or open(f"{P}/{tg}.conv").read().strip() != "1": res["stack"].append(dict(D=D, missing=True)); continue
        conv = [open(f"{P}/{t}.conv").read().strip() for t in (tg, tc, ta)]
        c, ps = load(f"{P}/{tg}.rho"); _, pc = load(f"{P}/{tc}.rho"); _, pa = load(f"{P}/{ta}.rho")
        nz = len(ps); dz = c / nz; z = np.arange(nz) * dz; dl = (ps - pc - pa) / c
        at = read(f"{X}/{comp}/scan/D+{D:02d}.00/POSCAR"); zz = at.positions[:, 2] % c; A = float(np.linalg.norm(np.cross(at.cell[0], at.cell[1])))
        catz, anz = zz[:8], zz[8:]; zcat, zan = cm(catz, c), cm(anz, c)
        rel = lambda v, z0: (v - z0 + c / 2) % c - c / 2
        cl, ch = rel(catz, zcat).min(), rel(catz, zcat).max(); al, ah = rel(anz, zan).min(), rel(anz, zan).max()
        o = []
        for side in (+1, -1):
            edge = zcat + (ch if side == 1 else cl); g = (((zan + al) - edge) % c) if side == 1 else ((edge - (zan + ah)) % c); zmid = (edge + side * g / 2) % c
            def seg(z0, z1, s):
                L = ((z1 - z0) * s) % c; t = np.arange(0, L, dz); y = np.interp((z0 + s * t) % c, np.r_[z, c], np.r_[dl, dl[0]])
                return -np.sum(y) * dz, (np.sum(t * y) / np.sum(y) if abs(np.sum(y)) > 1e-9 else np.nan), L
            qc, cc, Lc = seg(zcat, zmid, side); qa, ca, La = seg(zan, zmid, -side)
            o.append(dict(g=g, qc=qc, d=g - ((Lc - cc) + (La - ca))))
        Q = sum(x["qc"] for x in o); g = np.mean([x["g"] for x in o]); d = np.mean([x["d"] for x in o])
        mc, pc_ = mu_layer(tc, read(f"{X}/{comp}/ref/D+{D:02d}.00_cation/POSCAR").positions[:, 2]); ma, pa_ = mu_layer(ta, read(f"{X}/{comp}/ref/D+{D:02d}.00_anion/POSCAR").positions[:, 2])
        dphi = Q * 180.95 * (g - d) / (2 * A)
        res["stack"].append(dict(D=D, g=g, Q=Q, delta=d, mu_cat=mc, mu_an=ma, dmu=mc - ma, dphi=dphi, ratio=dphi / (mc - ma), conv=conv, vflat=max(pc_, pa_), A=A))
    for lay in ("cation", "anion"):
        rows = []
        n0 = f"{comp}_ref_D+30.00_{lay}"
        pos = read(f"{X}/{comp}/ref/D+30.00_{lay}/POSCAR").positions[:, 2]
        m0, _ = mu_layer(n0, pos); rows.append(dict(q=0.0, mu=m0, E=toten(f"{P}/{n0}.toten"), EF=ef(f"{P}/{n0}.efermi"), inside=1.0, conv=open(f"{P}/{n0}.conv").read().strip()))
        c0, r0 = load(f"{P}/{n0}.rho")
        for f in sorted(glob.glob(f"{P}/{comp}_label_{lay}_D+30.00_q*.V")):
            t = os.path.basename(f)[:-2]; q = float(t.split("_q")[1]); m, _ = mu_layer(t, pos)
            c, r = load(f"{P}/{t}.rho"); nz = len(r); zg = np.arange(nz) * c / nz; dr = (r - r0) / c; zc = cm(pos, c)
            near = np.abs((zg - zc + c / 2) % c - c / 2) <= 4.0; added = dr.sum() * c / nz
            rows.append(dict(q=q, mu=m, E=toten(f"{P}/{t}.toten"), EF=ef(f"{P}/{t}.efermi"), inside=float(dr[near].sum() * c / nz / added) if abs(added) > 1e-6 else np.nan, conv=open(f"{P}/{t}.conv").read().strip()))
        rows.sort(key=lambda x: x["q"]); res["labels"][lay] = rows
    out[comp] = res
json.dump(out, open(os.path.join(H, "x24_checks.json"), "w"), indent=1, default=float)
for comp, res in out.items():
    print(f"\n## {comp}   (X23 neutral-layer dmu {X23[comp]:.2f} eV)")
    print(" D    g     Q(e)   delta  dmu_iso  dphi/dmu  conv")
    for r in res["stack"]:
        if r.get("missing"): print(f"{r['D']:3d}  missing"); continue
        print(f"{r['D']:3d} {r['g']:5.2f} {r['Q']:+.4f} {r['delta']:5.2f} {r['dmu']:7.3f} {r['ratio']:7.3f}   {''.join(r['conv'])}")
    for lay, rows in res["labels"].items():
        qs = np.array([x["q"] for x in rows]); ms = np.array([x["mu"] for x in rows]); fit = [x for x in rows if -0.2 < x["q"] < 0.35]
        p = np.polyfit([x["q"] for x in fit], [x["mu"] for x in fit], 1); resid = [x["mu"] - np.polyval(p, x["q"]) for x in fit]
        jan = []
        for a, b in zip(rows[:-1], rows[1:]):
            jan.append((a["q"], b["q"], 1000 * ((b["E"] - a["E"]) / (b["q"] - a["q"]) + 0.5 * (a["EF"] + b["EF"]))))   # E(N) with N = N0 - q: dE/dq = -dE/dN = -E_F
        print(f"   {lay:6s} mu(q): " + " ".join(f"{x['q']:+.2f}:{x['mu']:.3f}" for x in rows) + f" | slope {p[0]:.2f} eV/e, max|resid| {1000*max(map(abs,resid)):.0f} meV (|q|<=0.3, q=-0.30 excl.)")
        print(f"          inside +-4 A: " + " ".join(f"{x['q']:+.2f}:{x['inside']:.2f}" for x in rows if x['q'] != 0) + "   Janak (meV): " + " ".join(f"{a:+.2f}>{b:+.2f}:{v:+.0f}" for a, b, v in jan) + f"   conv {''.join(x['conv'] for x in rows)}")
