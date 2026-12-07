"""X24 evaluation pairings (protocol mlip/X24_extension_protocol.md section 6; approved by the user 2026-11-13).
Same recipe as make_x24_data.py (functions copied unchanged): each compound's own tight-relaxed sqrt2 x sqrt2 cell, layers pulled apart
(c -> c + D, anion layer shifted by D/2), D = 6, 10, 15 A; per D the stack + the isolated cation and anion layer in the stack cell
(9 single points per pairing). Reference Q from planar Delta rho, Delta mu from the isolated layers. Never used for training.
Usage: python make_x24_eval.py valid   -> Pb2F2_Co2As2 (validation pairing, scheduler/EMA selection only)
       python make_x24_eval.py test    -> the 14 test pairings (only after the predictions are written)
Writes eval_<set>_dirs.txt and eval_<set>_groups.txt (groups of <= 10)."""
import os, re, sys, numpy as np
from ase.io import read, write
from ase.build import make_supercell
H = os.path.dirname(os.path.abspath(__file__)); DFT = os.path.join(H, "..")
SETS = {"valid": ["Pb2F2_Co2As2"],
        "test": ["Bi2O2_Fe2As2", "Bi2O2_Cr2Si2", "Bi2O2_Co2As2", "Bi2O2_Ni2As2", "Pb2F2_Fe2Bi2", "Pb2F2_Cr2As2", "Pb2F2_Fe2As2",
                 "Pb2F2_Pd2As2", "Y2O2_Cr2As2", "Y2O2_Fe2Bi2", "Y2O2_Ni2As2", "Y2O2_Fe2As2", "Y2O2_Cr2Si2", "La2O2_Cr2Si2"]}
CATSP = {"Bi2O2": ("Bi", "O"), "Pb2F2": ("Pb", "F"), "Y2O2": ("Y", "O"), "La2O2": ("La", "O")}
INC = open(os.path.join(DFT, "X2_physics_probe/LaFeAsO/D+15.00/INCAR")).read()
def incar(name):
    s = re.sub(r"SYSTEM\s*=.*", f"SYSTEM  = X24_{name}", INC); return re.sub(r"LCHARG\s*=\s*\.FALSE\.", "LCHARG  = .TRUE.", s)
def source(cmp):
    for ph in ("P1_core_phonon", "P2_ext_phonon", "P3_novel_phonon"):
        p = os.path.join(DFT, ph, cmp, "tight_relax", "CONTCAR")
        if os.path.exists(p): return p
    raise FileNotFoundError(cmp)
def base(cmp):   # unchanged from make_x24_data.py
    a = read(source(cmp)); cs = CATSP[cmp.split("_")[0]]
    if len(a) == 8: a = make_supercell(a, [[1, 1, 0], [-1, 1, 0], [0, 0, 1]])
    assert len(a) == 16 and abs(a.cell[2][0]) < 1e-6 and abs(a.cell[2][1]) < 1e-6, cmp
    sym = a.get_chemical_symbols(); f = a.get_scaled_positions(); c = a.cell.lengths()[2]
    zl = np.array([f[i, 2] for i, s in enumerate(sym) if s == cs[1]]); zl0 = np.angle(np.mean(np.exp(2j * np.pi * zl))) / (2 * np.pi) % 1.0
    dist = lambda z: abs((z - zl0 + 0.5) % 1.0 - 0.5) * c
    cat = [i for i, s in enumerate(sym) if s == cs[1] or (s == cs[0] and dist(f[i, 2]) < 2.0)]
    an = [i for i in range(len(a)) if i not in cat]; assert len(cat) == 8 and len(an) == 8, (cmp, len(cat), len(an))
    order = sorted(cat, key=lambda i: sym[i]) + sorted(an, key=lambda i: sym[i]); a = a[order]; cat = list(range(8)); an = list(range(8, 16))
    f = a.get_scaled_positions()
    za = (np.angle(np.mean(np.exp(2j * np.pi * f[an, 2]))) / (2 * np.pi)) % 1.0
    for i in an: f[i, 2] = za + ((f[i, 2] - za + 0.5) % 1.0 - 0.5)
    for i in cat: f[i, 2] = (za - 1.0) + ((f[i, 2] - (za - 1.0)) % 1.0)
    a.set_scaled_positions(f); return a, cat, an
def stack(a, an, D):
    c0 = a.cell.lengths()[2]; b = a.copy(); cell = b.cell.array.copy(); cell[2] *= (c0 + D) / c0
    pos = a.get_positions().copy(); pos[an, 2] += D / 2; b.set_cell(cell, scale_atoms=False); b.set_positions(pos); b.wrap(); return b
which = sys.argv[1]; dirs = []
for cmp in SETS[which]:
    a, cat, an = base(cmp)
    for D in (6, 10, 15):
        s = stack(a, an, D)
        for tag, at in (("stack", s), ("cation", s[cat]), ("anion", s[an])):
            d = f"eval_{which}/{cmp}/D{D:+06.2f}_{tag}"; os.makedirs(os.path.join(H, d), exist_ok=True)
            write(os.path.join(H, d, "POSCAR"), at, format="vasp", direct=True, sort=False)
            open(os.path.join(H, d, "INCAR"), "w").write(incar(d.replace("/", "_"))); dirs.append(d)
    print(cmp, a.get_chemical_formula(), [a[i].symbol for i in cat], [a[i].symbol for i in an], round(a.cell.lengths()[2], 3))
open(os.path.join(H, f"eval_{which}_dirs.txt"), "w").write("\n".join(dirs) + "\n")
open(os.path.join(H, f"eval_{which}_groups.txt"), "w").write("\n".join(" ".join(dirs[i:i + 10]) for i in range(0, len(dirs), 10)) + "\n")
print(len(dirs), "dirs")
