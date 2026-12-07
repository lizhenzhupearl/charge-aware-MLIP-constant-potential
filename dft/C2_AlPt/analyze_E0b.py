"""C2-E0b: convergence of Delta mu_iso and Q_ind with ENCUT / KSPACING (EXPERIMENTS 'C2-E0 ... PRE-REGISTRATION').
W = E_F - V(z_vac), z_vac opposite the slab centre (as B2). Delta mu_iso = W_Al - W_Pt (Al is the donor, cf. W_cat - W_an).
Q_ind: Delta rho = rho_stack - rho_Al - rho_Pt (planar), charge integrated from the Al slab centre to both gap midplanes (as X4)."""
import glob, os, re
import numpy as np
from ase.io import read
H = os.path.dirname(os.path.abspath(__file__)); P = os.path.join(H, "planar_E0b")
cm = lambda v, c: (np.angle(np.mean(np.exp(2j * np.pi * v / c))) / (2 * np.pi) * c) % c


def load(t):
    V = np.loadtxt(f"{P}/{t}.V"); rho = np.loadtxt(f"{P}/{t}.rho")
    h = open(f"{P}/{t}.V").readline(); c = float(re.search(r"c=([\d.]+)", h).group(1))
    ef = float(open(f"{P}/{t}.efermi").read().split()[2]); conv = int(open(f"{P}/{t}.conv").read().split()[0])
    return V, rho, c, ef, conv


rows = []
SETS = [(400, 0.15), (500, 0.15), (600, 0.15), (500, 0.20), (500, 0.12), (400, 0.10), (400, 0.08)]
for enc, ks in SETS:
    if not os.path.exists(f"{P}/E0b_stack_E{enc}_K{ks:.2f}.V"): continue
    tag = f"E{enc}_K{ks:.2f}"; out = {"set": tag}
    W = {}
    for el in ("Al", "Pt"):
        t = f"E0b_iso{el}_{tag}"; V, rho, c, ef, conv = load(t)
        at = read(os.path.join(H, "E0b", f"iso{el}_{tag}", "POSCAR")); z = np.arange(len(V)) * c / len(V)
        zv = (cm(at.positions[:, 2] % c, c) + c / 2) % c
        W[el] = ef - float(np.interp(zv, z, V, period=c)); out[f"conv_{el}"] = conv
    out["W_Al"], out["W_Pt"], out["dmu"] = W["Al"], W["Pt"], W["Al"] - W["Pt"]
    Vs, rs, c, efs, convs = load(f"E0b_stack_{tag}"); ra = load(f"E0b_isoAl_{tag}")[1]; rp = load(f"E0b_isoPt_{tag}")[1]
    nz = len(rs); dz = c / nz; z = np.arange(nz) * dz
    vol_c = None
    st = read(os.path.join(H, "E0b", f"stack_{tag}", "POSCAR")); A = np.linalg.norm(np.cross(st.cell[0], st.cell[1]))
    dlam = (rs - ra - rp) / c                                   # electron line density per A (CHGCAR = rho*V; planar avg / c)
    zz = st.positions[:, 2] % c; sym = np.array(st.get_chemical_symbols())
    zal, zpt = cm(zz[sym == "Al"], c), cm(zz[sym == "Pt"], c)
    zmid1 = (zal + ((zpt - zal) % c) / 2) % c; zmid2 = (zpt + ((zal - zpt) % c) / 2) % c
    def integ(z0, z1):                                           # electrons between z0 and z1 going +z
        L = (z1 - z0) % c; t = np.arange(0, L, dz); y = np.interp((z0 + t) % c, np.r_[z, c], np.r_[dlam, dlam[0]]); return float(y.sum() * dz)
    Q = -(integ(zmid2, zal) + integ(zal, zmid1))                 # charge (+e) gained by the Al half-cell
    out.update(Q=Q, conv_stack=convs, Ne_check=float(dlam.sum() * dz))
    rows.append(out)
ref = rows[-1]                                                   # tightest k (0.12) at 500; also compare with 600
for r in rows:
    print(f"{r['set']}: W_Al {r['W_Al']:+.4f}  W_Pt {r['W_Pt']:+.4f}  dmu {r['dmu']:.4f}  Q {r['Q']:+.4f}  "
          f"conv {r['conv_Al']}{r['conv_Pt']}{r['conv_stack']}  sum(drho) {r['Ne_check']:+.1e}")
