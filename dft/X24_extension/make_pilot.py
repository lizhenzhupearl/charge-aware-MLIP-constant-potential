"""X24 timing pilot (EXPERIMENTS "X24"): one training pairing, Pb2F2_Ni2As2, in the sqrt2 x sqrt2 16-atom cell (same cell type and
charge-per-cell convention as the LaFeAsO/CaFeAsF data). X2 geometry convention (c -> c + D, anion layer shifted by D/2), X2 INCAR, NM.
Runs: bulk D=0; stacks D=6, 15; isolated layers in the D=15 cell; charged layers in the D=30 cell (anion q=+0.15, cation q=-0.15).
Charged runs carry a file QCHARGE; the PBS script appends NELECT = N0 - q after building the POTCAR."""
import os, re, sys, numpy as np
from ase.io import read, write
from ase.build import make_supercell
H = os.path.dirname(os.path.abspath(__file__)); DFT = os.path.join(H, "..")
INC = open(os.path.join(DFT, "X2_physics_probe/LaFeAsO/D+15.00/INCAR")).read()
CATSP = {"Pb", "F", "Bi", "O", "La", "Y", "Ca"}
def incar(name): return re.sub(r"SYSTEM\s*=.*", f"SYSTEM  = X24_{name}", INC)
def base(cmp):
    a = read(os.path.join(DFT, "P1_core_phonon", cmp, "tight_relax", "CONTCAR"))
    if len(a) == 8: a = make_supercell(a, [[1, 1, 0], [-1, 1, 0], [0, 0, 1]])
    assert len(a) == 16 and abs(a.cell[2][0]) < 1e-6 and abs(a.cell[2][1]) < 1e-6
    a = a[np.argsort([(s not in CATSP, s) for s in a.get_chemical_symbols()], axis=0)[:, 0]] if False else a
    order = sorted(range(len(a)), key=lambda i: (a[i].symbol not in CATSP, a[i].symbol)); a = a[order]
    sym = a.get_chemical_symbols(); cat = [i for i, s in enumerate(sym) if s in CATSP]; an = [i for i in range(len(a)) if i not in cat]
    f = a.get_scaled_positions(); za = f[an, 2].mean()
    for i in cat: f[i, 2] = (za - 1.0) + ((f[i, 2] - (za - 1.0)) % 1.0)
    a.set_scaled_positions(f); return a, cat, an
def stack(a, an, D):
    c0 = a.cell.lengths()[2]; b = a.copy(); cell = b.cell.array.copy(); cell[2] *= (c0 + D) / c0
    pos = a.get_positions().copy(); pos[an, 2] += D / 2; b.set_cell(cell, scale_atoms=False); b.set_positions(pos); b.wrap(); return b
def put(d, at, q=None):
    os.makedirs(os.path.join(H, d), exist_ok=True); write(os.path.join(H, d, "POSCAR"), at, format="vasp", direct=True, sort=False)
    open(os.path.join(H, d, "INCAR"), "w").write(incar(d.replace("/", "_")))
    if q is not None: open(os.path.join(H, d, "QCHARGE"), "w").write(f"{q:+.2f}\n")
    print(d, at.get_chemical_formula(), "c=%.2f" % at.cell.lengths()[2], "" if q is None else f"q={q:+.2f}")
cmp = "Pb2F2_Ni2As2"; a, cat, an = base(cmp); dirs = []
for D in (0, 6, 15):
    s = stack(a, an, D); d = f"pilot/{cmp}/D{D:+06.2f}"; put(d, s); dirs.append(d)
s = stack(a, an, 15)
for tag, keep in (("cation", cat), ("anion", an)): d = f"pilot/{cmp}/D+15.00_{tag}"; put(d, s[keep]); dirs.append(d)
s = stack(a, an, 30)
for tag, keep, q in (("anion", an, +0.15), ("cation", cat, -0.15)): d = f"pilot/{cmp}/D+30.00_{tag}_q{q:+.2f}"; put(d, s[keep], q); dirs.append(d)
open(os.path.join(H, "pilot_dirs.txt"), "w").write("\n".join(dirs) + "\n")
