"""X25, partition-free comparison: dipole of the induced charge between the centre planes of the cation and the anion layer
(half cell; by mirror symmetry of each layer this region is neutral, so p = integral of z*rho_ind dz is origin-independent and the
potential difference between the two centre planes is p / (eps0 A)). DFT: rho_ind = -(rho_stack - rho_cat - rho_an). Models: Gaussian
multipoles (x25_linedens.npz). D = 6 uses the X4 planar files."""
import os, json, numpy as np
from ase.io import read
H = os.path.dirname(os.path.abspath(__file__)); X2 = os.path.join(H, "..", "X2_physics_probe"); X4P = os.path.join(H, "..", "X4_validation", "results", "planar")
CAT = {"LaFeAsO": {"La", "O"}, "CaFeAsF": {"Ca", "F"}}; LD = np.load(os.path.join(H, "x25_linedens.npz"))
def load(fn):
    l = open(fn).read().split("\n"); c = float(l[0].split("c=")[1].split()[0]); return c, np.array([float(x) for x in l[1:] if x.strip()])
def cm(z, c): return (np.angle(np.mean(np.exp(2j * np.pi * z / c))) / (2 * np.pi) * c) % c
def half(rho, c, zc, za):
    n = len(rho); dz = c / n; z = np.arange(n) * dz; L = (za - zc) % c; u = (z - zc) % c; m = u < L
    return float(rho[m].sum() * dz), float((u[m] * rho[m]).sum() * dz), L
out = {}
for comp in CAT:
    for D in (0, 2, 3, 4, 6):
        P = X4P if D == 6 else os.path.join(H, "planar"); tag = f"{comp}_D{D:02d}"
        c, ps = load(f"{P}/{tag}.stack.rho"); _, pc = load(f"{P}/{tag}.cation.rho"); _, pa = load(f"{P}/{tag}.anion.rho"); rho = -(ps - pc - pa) / c
        at = read(f"{X2}/{comp}/D+{D:02d}.00/POSCAR"); zz = at.positions[:, 2] % c; ic = np.array([s in CAT[comp] for s in at.get_chemical_symbols()])
        zc, za = cm(zz[ic], c), cm(zz[~ic], c); A = np.linalg.norm(np.cross(at.cell[0], at.cell[1]))
        q0, p0, L = half(rho, c, zc, za); row = {"L": L, "q_half_dft": q0, "p_dft": p0, "dV_dft_V": -p0 * 180.95 / A}
        s = f"{comp} D={D}: DFT half-cell charge {q0:+.3f} e, p = {p0:+.3f} eA (dV {-p0 * 180.95 / A:+.2f} V) | p_model/p_DFT:"
        for k in LD.files:
            st, cp, d = k.split("|")
            if cp == comp and int(d) == D:
                q, p, _ = half(LD[k].astype(float), c, zc, za); name = st.split("/")[1]; row[name] = p / p0; s += f"  {name[:14]} {p / p0:+.2f}"
        out[f"{comp}/{D}"] = row; print(s)
json.dump(out, open(os.path.join(H, "x25_dipole.json"), "w"), indent=1)
