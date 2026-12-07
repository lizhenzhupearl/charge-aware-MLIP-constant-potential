"""X24 training data for the six new training pairings (EXPERIMENTS "X24"; user go-ahead 2026-11-12). Recipe = X15 + X2 + X4 + B2, unchanged
except for the compounds. NM PBE single points, X2 INCAR (700 eV, KSPACING 0.15, LVHAR), sqrt2 x sqrt2 16-atom cells, X2 geometry
convention (c -> c + D, anion layer shifted by D/2; each of the two gaps widens by D/2).
Per compound:
  scan/   rigid stacks at D = 0, 2, 2.5, ..., 30 (22 points; X2 grid + X15 dense grid), CHGCAR kept.
  ref/    isolated cation and anion layers in the stack cells at D = 6, 8, 10, 12, 15, 18, 20, 25, 30 (X4; 18) -> DFT Q, delta, dmu.
  label/  charged isolated layers in the D = 30 cell, q = -0.30, -0.15, -0.05, +0.05, +0.15, +0.30 e per cell (B2; 12). File QCHARGE;
          the PBS script sets NELECT = N0 - q.
  bulk/   80 configs: D = 0, random strain +-5 % along the three cell vectors, Gaussian rattle sigma in [0.03, 0.08] A.
  sep/    70 configs: stacks at D = 2 (20), 6 (25), 15 (25), in-plane strain +-2 %, rattle sigma in [0.03, 0.06] A.
  iso/    isolated layers at the identical geometry for 20 sep configs (10 at D = 6, 10 at D = 15; 40).
atoms/    isolated atoms of the new elements (spin-polarised, 15 x 15.5 x 16 A box) for the E0s.
Seed 2026111200. Writes all_dirs.txt and pending_groups.txt (groups of <= 10)."""
import os, re, numpy as np
from ase import Atoms
from ase.io import read, write
from ase.build import make_supercell
H = os.path.dirname(os.path.abspath(__file__)); DFT = os.path.join(H, "..")
rng = np.random.default_rng(2026111200)
COMPS = ["Bi2O2_Cr2As2", "Bi2O2_Fe2Bi2", "Pb2F2_Ni2As2", "Pb2F2_Cr2Si2", "Y2O2_Co2As2", "La2O2_Pd2As2"]
CATSP = {"Bi2O2": ("Bi", "O"), "Pb2F2": ("Pb", "F"), "Y2O2": ("Y", "O"), "La2O2": ("La", "O")}
INC = open(os.path.join(DFT, "X2_physics_probe/LaFeAsO/D+15.00/INCAR")).read()
ATINC = open(os.path.join(DFT, "X15_data/atoms/As/INCAR")).read()
def incar(name, lcharg=True):
    s = re.sub(r"SYSTEM\s*=.*", f"SYSTEM  = X24_{name}", INC); return re.sub(r"LCHARG\s*=\s*\.TRUE\.", f"LCHARG  = {'.TRUE.' if lcharg else '.FALSE.'}", s)
def source(cmp):
    for ph in ("P1_core_phonon", "P2_ext_phonon", "P3_novel_phonon"):
        p = os.path.join(DFT, ph, cmp, "tight_relax", "CONTCAR")
        if os.path.exists(p): return p
    raise FileNotFoundError(cmp)
def base(cmp):
    a = read(source(cmp)); cs = CATSP[cmp.split("_")[0]]
    if len(a) == 8: a = make_supercell(a, [[1, 1, 0], [-1, 1, 0], [0, 0, 1]])
    assert len(a) == 16 and abs(a.cell[2][0]) < 1e-6 and abs(a.cell[2][1]) < 1e-6, cmp
    # anion-layer atoms: everything that is not the cation metal or its ligand; Bi2O2_Fe2Bi2 has Bi in both layers -> split by z
    sym = a.get_chemical_symbols(); f = a.get_scaled_positions(); c = a.cell.lengths()[2]
    zl = np.array([f[i, 2] for i, s in enumerate(sym) if s == cs[1]]); zl0 = np.angle(np.mean(np.exp(2j * np.pi * zl))) / (2 * np.pi) % 1.0
    dist = lambda z: abs((z - zl0 + 0.5) % 1.0 - 0.5) * c
    cat = [i for i, s in enumerate(sym) if s == cs[1] or (s == cs[0] and dist(f[i, 2]) < 2.0)]
    an = [i for i in range(len(a)) if i not in cat]; assert len(cat) == 8 and len(an) == 8, (cmp, len(cat), len(an))
    order = sorted(cat, key=lambda i: sym[i]) + sorted(an, key=lambda i: sym[i]); a = a[order]; cat = list(range(8)); an = list(range(8, 16))   # convention: atoms 1-8 cation layer, 9-16 anion layer, species grouped within each
    f = a.get_scaled_positions(); za = f[an, 2].mean()
    za = (np.angle(np.mean(np.exp(2j * np.pi * f[an, 2]))) / (2 * np.pi)) % 1.0
    for i in an: f[i, 2] = za + ((f[i, 2] - za + 0.5) % 1.0 - 0.5)
    for i in cat: f[i, 2] = (za - 1.0) + ((f[i, 2] - (za - 1.0)) % 1.0)
    a.set_scaled_positions(f); return a, cat, an
def stack(a, an, D):
    c0 = a.cell.lengths()[2]; b = a.copy(); cell = b.cell.array.copy(); cell[2] *= (c0 + D) / c0
    pos = a.get_positions().copy(); pos[an, 2] += D / 2; b.set_cell(cell, scale_atoms=False); b.set_positions(pos); b.wrap(); return b
dirs = []
def put(d, at, lcharg=True, q=None):
    os.makedirs(os.path.join(H, d), exist_ok=True); write(os.path.join(H, d, "POSCAR"), at, format="vasp", direct=True, sort=False)
    open(os.path.join(H, d, "INCAR"), "w").write(incar(d.replace("/", "_"), lcharg))
    if q is not None: open(os.path.join(H, d, "QCHARGE"), "w").write(f"{q:+.2f}\n")
    dirs.append(d)
rep = []
for cmp in COMPS:
    a, cat, an = base(cmp); n0 = len(dirs)
    s6 = stack(a, an, 6); z = s6.positions[:, 2]; c6 = s6.cell.lengths()[2]
    gap = [min(abs((s6.positions[i, 2] - s6.positions[j, 2] + c6 / 2) % c6 - c6 / 2) for i in cat for j in an)]
    for D in (0, 2, 2.5, 3.5, 4.5, 5, 5.5, 6, 6.5, 7, 7.5, 8, 9, 10, 11, 12, 13, 15, 18, 20, 25, 30): put(f"{cmp}/scan/D{D:+06.2f}", stack(a, an, D))
    for D in (6, 8, 10, 12, 15, 18, 20, 25, 30):
        s = stack(a, an, D)
        for tag, keep in (("cation", cat), ("anion", an)): put(f"{cmp}/ref/D{D:+06.2f}_{tag}", s[keep])
    s = stack(a, an, 30)
    for tag, keep in (("cation", cat), ("anion", an)):
        for q in (-0.30, -0.15, -0.05, +0.05, +0.15, +0.30): put(f"{cmp}/label/{tag}_D+30.00_q{q:+.2f}", s[keep], q=q)
    for i in range(80):
        b = a.copy(); e = rng.uniform(-0.05, 0.05, 3); b.set_cell(b.cell.array * (1 + e)[:, None], scale_atoms=True)
        b.positions += rng.normal(0, rng.uniform(0.03, 0.08), b.positions.shape); put(f"{cmp}/bulk/b{i:03d}", b, lcharg=False)
    k = 0
    for D, n in ((2, 20), (6, 25), (15, 25)):
        s0 = stack(a, an, D)
        for i in range(n):
            b = s0.copy(); e = rng.uniform(-0.02, 0.02, 2); cell = b.cell.array.copy(); cell[0] *= 1 + e[0]; cell[1] *= 1 + e[1]
            b.set_cell(cell, scale_atoms=True); b.positions += rng.normal(0, rng.uniform(0.03, 0.06), b.positions.shape)
            want = D in (6, 15) and i < 10; put(f"{cmp}/sep/s{k:03d}_D{D:02d}", b, lcharg=want)
            if want:
                for tag, keep in (("cation", cat), ("anion", an)): put(f"{cmp}/iso/s{k:03d}_D{D:02d}_{tag}", b[keep])
            k += 1
    rep.append((cmp, a.get_chemical_formula(), [a[i].symbol for i in cat], [a[i].symbol for i in an], round(a.cell.lengths()[2], 3), round(gap[0], 2), len(dirs) - n0))
for el in ("Bi", "Pb", "Y", "Ni", "Pd", "Co", "Cr", "Si"):
    d = f"atoms/{el}"; os.makedirs(os.path.join(H, d), exist_ok=True)
    write(os.path.join(H, d, "POSCAR"), Atoms(el, positions=[[7.0, 7.3, 7.6]], cell=[15.0, 15.5, 16.0], pbc=True), format="vasp", direct=True)
    open(os.path.join(H, d, "INCAR"), "w").write(re.sub(r"SYSTEM\s*=.*", f"SYSTEM  = X24_atom_{el}", ATINC)); dirs.append(d)
open(os.path.join(H, "all_dirs.txt"), "w").write("\n".join(dirs) + "\n")
groups = [dirs[i:i + 10] for i in range(0, len(dirs), 10)]
open(os.path.join(H, "pending_groups.txt"), "w").write("\n".join(" ".join(g) for g in groups) + "\n")
for r in rep: print(r)
print(len(dirs), "dirs,", len(groups), "groups")
