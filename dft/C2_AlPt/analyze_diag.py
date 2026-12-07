"""C2 diagnostics (EXPERIMENTS 'C2 diagnostics ... PRE-REGISTRATION'). (a) E_int remainder vs k / sigma; (b) charged slabs in D10 cell."""
import re
import numpy as np
from ase.io import read
cm = lambda v, c: (np.angle(np.mean(np.exp(2j * np.pi * v / c))) / (2 * np.pi) * c) % c
def files(t, P):
    V = np.loadtxt(f"{P}/{t}.V"); r = np.loadtxt(f"{P}/{t}.rho"); c = float(re.search(r"c=([\d.]+)", open(f"{P}/{t}.V").readline()).group(1))
    ef = float(open(f"{P}/{t}.efermi").read().split()[2]); E = float(open(f"{P}/{t}.toten").read().split()[4]); return V, r, c, ef, E
DMU = 1.5711
base = {15: (-18.8, 0.0413), 25: (-9.0, 0.0223)}                  # production E_int (meV) and Q (C2 DFT checks)
for tag, D in (("k008", 15), ("k008", 25), ("s005", 15)):
    Es = files(f"diag_{tag}_stack_D{D}", "planar_diag")[4]; Ea = files(f"diag_{tag}_isoAl_D{D}", "planar_diag")[4]; Ep = files(f"diag_{tag}_isoPt_D{D}", "planar_diag")[4]
    Eint = 1000 * (Es - Ea - Ep); ct = -0.5 * base[D][1] * DMU * 1000
    print(f"(a) {tag} D{D}: E_int {Eint:7.2f} meV (production {base[D][0]})  -1/2 Q dmu {ct:6.1f}  remainder {Eint - ct:+6.1f} (production {base[D][0] - ct:+.1f})")
for el in ("Al", "Pt"):
    V0, r0, c, ef0, E0 = files(f"data_ref_iso{el}_D10", "planar_data"); at = read(f"data/ref_iso{el}_D10/POSCAR")
    zz = at.positions[:, 2] % c; zc = cm(zz, c); half = np.max(np.abs((zz - zc + c / 2) % c - c / 2)); z = np.arange(len(V0)) * c / len(V0)
    rows = [(0.0, ef0 - float(np.interp((zc + c / 2) % c, z, V0, period=c)), ef0, E0, 1.0)]
    for q in (-0.15, -0.05, 0.05, 0.15, 0.30):
        V, r, _, ef, E = files(f"diag_chg10_iso{el}_q{q:+.2f}", "planar_diag")
        d = (r - r0) / len(r); u = (z - zc + c / 2) % c - c / 2
        rows.append((q, ef - float(np.interp((zc + c / 2) % c, z, V, period=c)), ef, E, float(d[np.abs(u) < half + 4].sum() / d.sum())))
    rows.sort()
    jan = [1000 * ((b[3] - a[3]) / (b[0] - a[0]) + 0.5 * (a[2] + b[2])) for a, b in zip(rows[:-1], rows[1:])]
    print(f"(b) {el} D10 cell: q {[r[0] for r in rows]}\n    in-slab fraction {[round(r[4], 2) for r in rows]}\n    W {[round(r[1], 3) for r in rows]}\n    Janak (meV) {[round(x) for x in jan]}")
