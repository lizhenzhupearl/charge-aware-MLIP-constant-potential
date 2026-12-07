"""X25: DFT planar-integrated layer charge at small gaps. Q = -(integral of induced electron line density over the cation region),
cation region = between the midplanes of the two gaps (X4 / x17_dipole_audit definition). Check: D = 6 from the X4 files must give 0.279 / QIND."""
import os, json, numpy as np
from ase.io import read
H = os.path.dirname(os.path.abspath(__file__)); X2 = os.path.join(H, "..", "X2_physics_probe"); X4P = os.path.join(H, "..", "X4_validation", "results", "planar")
CAT = {"LaFeAsO": {"La", "O"}, "CaFeAsF": {"Ca", "F"}}
def load(fn):
    l = open(fn).read().split("\n"); c = float(l[0].split("c=")[1].split()[0]); return c, np.array([float(x) for x in l[1:] if x.strip()])
def cm(z, c): return (np.angle(np.mean(np.exp(2j * np.pi * z / c))) / (2 * np.pi) * c) % c
def Q(comp, D, P):
    tag = f"{comp}_D{D:02d}"; c, ps = load(f"{P}/{tag}.stack.rho"); _, pc = load(f"{P}/{tag}.cation.rho"); _, pa = load(f"{P}/{tag}.anion.rho")
    nz = len(ps); dz = c / nz; z = (np.arange(nz)) * dz; dl = (ps - pc - pa) / c          # induced electrons per A
    at = read(f"{X2}/{comp}/D+{D:02d}.00/POSCAR"); zz = at.positions[:, 2] % c; iscat = np.array([s in CAT[comp] for s in at.get_chemical_symbols()])
    zc, za = cm(zz[iscat], c), cm(zz[~iscat], c); rel = lambda v, z0: (v - z0 + c / 2) % c - c / 2
    rc, ra = rel(zz[iscat], zc), rel(zz[~iscat], za)
    g_up = ((za + ra.min()) - (zc + rc.max())) % c; g_dn = ((zc + rc.min()) - (za + ra.max())) % c
    lo, hi = rc.min() - g_dn / 2, rc.max() + g_up / 2; r = rel(z, zc); m = (r >= lo) & (r < hi)
    return float(-dl[m].sum() * dz), g_up, float(np.abs(dl).sum() * dz / 2), float((ps.sum() - pc.sum() - pa.sum()) / nz)
out = {}
for comp in CAT:
    q6, g6, _, _ = Q(comp, 6, X4P); print(f"{comp} check D=6 (X4 files): Q = {q6:.4f}  gap {g6:.2f}")
    for D in (0, 2, 3, 4):
        q, g, moved, dn = Q(comp, D, os.path.join(H, "planar")); out[f"{comp}/{D}"] = dict(Q=q, gap=g, moved=moved, dN=dn)
        print(f"{comp} D={D}: gap {g:.2f} A  Q_planar = {q:+.4f} e   total |induced| / 2 = {moved:.3f} e   electron-count mismatch {dn:+.2e}")
json.dump(out, open(os.path.join(H, "x25_dft.json"), "w"), indent=1)
