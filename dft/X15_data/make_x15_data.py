"""X15 MACE-SCF training data (approved by the user 2026-10-15). NM PBE single points, settings = X2 (700 eV, KSPACING 0.15, LVHAR).
Per compound (LaFeAsO, CaFeAsF; base geometries = X2 rigid-separation POSCARs, 16-atom sqrt2 cells):
  bulk/   80 configs: D = 0 stack, random strain (exx, eyy, ezz in [-3, +3] %), Gaussian rattle sigma in [0.03, 0.08] A.
  sep/    70 configs: rattled (sigma 0.03-0.06 A) + in-plane strain (+-2 %) stacks at D = 2 (20), 6 (25), 15 (25) A.
  iso/    for 20 of the sep configs (10 at D=6, 10 at D=15): isolated cation and anion layers at the identical geometry
          (40 calcs) -> partition-free Q_ind / first-moment labels from planar Delta rho (stack CHGCAR kept for these).
dense/  X2 dense grid D = 2.5 ... 13 (11 per compound), copied unchanged from dft/X2_physics_probe.
atoms/  6 isolated atoms (La Ca O F Fe As), spin-polarised, 15x15.5x16 A box, Gamma only, ISYM 0 -> fixed E0s.
Seeded RNG (seed 2026101500) -> reproducible."""
import os, shutil, numpy as np
from ase.io import read, write
from ase import Atoms
rng = np.random.default_rng(2026101500)
X2 = "../X2_physics_probe"; CAT = {"LaFeAsO": {"La", "O"}, "CaFeAsF": {"Ca", "F"}}
INC = open(f"{X2}/LaFeAsO/D+00.00/INCAR").read()
def incar(sys, lcharg):
    s = INC.split("\n"); out = []
    for l in s:
        if l.strip().startswith("SYSTEM"): l = f"   SYSTEM  = {sys}"
        if l.strip().startswith("LCHARG"): l = f"   LCHARG  = {'.TRUE.' if lcharg else '.FALSE.'}"
        out.append(l)
    return "\n".join(out)
def put(d, at, sys, lcharg):
    os.makedirs(d, exist_ok=True); write(f"{d}/POSCAR", at, format="vasp", direct=True, sort=False)
    open(f"{d}/INCAR", "w").write(incar(sys, lcharg))
dirs = []
for comp in CAT:
    b0 = read(f"{X2}/{comp}/D+00.00/POSCAR")
    for i in range(80):
        a = b0.copy(); e = rng.uniform(-0.03, 0.03, 3)
        a.set_cell(a.cell.array * (1 + e)[:, None], scale_atoms=True)          # strain along the three cell vectors
        a.positions += rng.normal(0, rng.uniform(0.03, 0.08), a.positions.shape)
        d = f"{comp}/bulk/b{i:03d}"; put(d, a, f"X15_{comp}_bulk_{i:03d}", False); dirs.append(d)
    k = 0; isod = []
    for D, n in [(2, 20), (6, 25), (15, 25)]:
        s0 = read(f"{X2}/{comp}/D+{D:02d}.00/POSCAR")
        for i in range(n):
            a = s0.copy(); e = rng.uniform(-0.02, 0.02, 2)
            cell = a.cell.array.copy(); cell[0] *= 1 + e[0]; cell[1] *= 1 + e[1]
            a.set_cell(cell, scale_atoms=True); a.positions += rng.normal(0, rng.uniform(0.03, 0.06), a.positions.shape)
            want_iso = D in (6, 15) and i < 10
            d = f"{comp}/sep/s{k:03d}_D{D:02d}"; put(d, a, f"X15_{comp}_sep_{k:03d}_D{D}", want_iso); dirs.append(d)
            if want_iso:
                sym = a.get_chemical_symbols()
                for tag, keep in [("cation", [j for j, x in enumerate(sym) if x in CAT[comp]]), ("anion", [j for j, x in enumerate(sym) if x not in CAT[comp]])]:
                    di = f"{comp}/iso/s{k:03d}_D{D:02d}_{tag}"; put(di, a[keep], f"X15_{comp}_iso_{k:03d}_{tag}", True); dirs.append(di)
            k += 1
    for D in [2.5, 3.5, 4.5, 5.0, 5.5, 6.5, 7.0, 7.5, 9.0, 11.0, 13.0]:
        src = f"{X2}/{comp}/D{D:+06.2f}"; d = f"{comp}/dense/D{D:+06.2f}"; os.makedirs(d, exist_ok=True)
        for f in ("POSCAR", "INCAR"): shutil.copy(f"{src}/{f}", f"{d}/{f}")
        dirs.append(d)
for el in ["La", "Ca", "O", "F", "Fe", "As"]:
    a = Atoms(el, positions=[[7.0, 7.3, 7.6]], cell=[15.0, 15.5, 16.0], pbc=True); d = f"atoms/{el}"
    os.makedirs(d, exist_ok=True); write(f"{d}/POSCAR", a, format="vasp", direct=True)
    inc = incar(f"X15_atom_{el}", False).replace("ISPIN   = 1", "ISPIN   = 2\n   ISYM    = 0\n   NUPDOWN = -1").replace("KSPACING = 0.15", "KSPACING = 10")
    inc = inc.replace("SIGMA   = 0.05", "SIGMA   = 0.01").replace("KPAR    = 2", "KPAR    = 1").replace("LVHAR   = .TRUE.", "LVHAR   = .FALSE.")
    open(f"{d}/INCAR", "w").write(inc + "\n   MAGMOM  = 5\n"); dirs.append(d)
open("all_dirs.txt", "w").write("\n".join(dirs) + "\n")
groups = [dirs[i:i + 10] for i in range(0, len(dirs), 10)]
open("pending_groups.txt", "w").write("\n".join(" ".join(g) for g in groups) + "\n")
print(len(dirs), "dirs,", len(groups), "groups of <=10")
