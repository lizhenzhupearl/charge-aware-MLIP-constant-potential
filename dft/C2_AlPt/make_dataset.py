"""C2 full dataset (protocol mlip/C2_metal_slabs_protocol.md §3). Settings fixed by E0b/E0c: ENCUT 400 eV, KSPACING = argv[1].
Groups (seeded, reproducible):
  bulk_<el>_r<amp>_<k>     fcc 2x2x2 conventional (32 at), own PBE a x (1 +- 1 %), rattle amp 0.03/0.06/0.10 A, 10 each
  slab_<el>_r<amp>_<k>     isolated 5L slab in the D15 stack cell, rattled, 10 per amp
  stack_D<D>_r<k>          stacks D = 2, 3, 4, 6, 8, 10, 15, rattle 0.05 A, 10 each
  contact_D<D>_r<k>        D = 1.0, 1.5, rattle 0.05 A, 5 each
  ref_stack_D<D>           unrattled stacks D = 2 ... 30 (labels / extrapolation)
  ref_iso<el>_D<D>         isolated slabs at each ref stack geometry (same cell) -> partition-free Q
  chg_iso<el>_q<q>         charged isolated slabs (D30 cell), q in {-0.15, -0.05, +0.05, +0.15, +0.30} (neutral = ref_iso_D30)
Usage: python make_dataset.py KSPACING"""
import os, sys
import numpy as np
from ase.build import bulk
from ase.io import write
from make_stack import stack, isolated

KS = float(sys.argv[1]); ENC = 400
A = {"Al": 4.0394, "Pt": 3.9676}
NVAL = {"Al": 3, "Pt": 10}
INC = """# C2 dataset single point (PBE, NM, no U); settings from E0b/E0c
   SYSTEM  = {tag}
   PREC    = Accurate
   ENCUT   = {enc}
   LREAL   = .FALSE.
   LASPH   = .TRUE.
   GGA     = PE
   ALGO    = Normal
   NELM    = 250
   ISMEAR  = 1
   SIGMA   = 0.10
   KSPACING = {ks}
   KGAMMA  = .TRUE.
   ISPIN   = 1
   IBRION  = -1
   NSW     = 0
   EDIFF   = 1E-6
   LVHAR   = {lv}
   LCHARG  = {lc}
   LWAVE   = .FALSE.
   NCORE   = 4
   KPAR    = 2
{extra}"""
rng = np.random.default_rng(2026102601)
dirs = []


def emit(tag, at, labels=False, nelect=None):
    d = f"data/{tag}"; os.makedirs(d, exist_ok=True)
    write(f"{d}/POSCAR", at, format="vasp", direct=True, sort=True)
    extra = f"   NELECT  = {nelect:.4f}\n" if nelect is not None else ""
    open(f"{d}/INCAR", "w").write(INC.format(tag=tag, enc=ENC, ks=KS, lv=".TRUE." if labels else ".FALSE.",
                                             lc=".TRUE." if labels else ".FALSE.", extra=extra))
    dirs.append(d)


def rattle(at, amp):
    b = at.copy(); b.positions += rng.normal(0.0, amp, b.positions.shape); return b


for el in ("Al", "Pt"):
    for amp in (0.03, 0.06, 0.10):
        for k in range(10):
            b = bulk(el, "fcc", a=A[el] * (1 + rng.uniform(-0.01, 0.01)), cubic=True).repeat((2, 2, 2))
            emit(f"bulk_{el}_r{amp:.2f}_{k}", rattle(b, amp))
s15 = stack(A["Al"], A["Pt"], 15.0)
for el in ("Al", "Pt"):
    for amp in (0.03, 0.06, 0.10):
        for k in range(10):
            emit(f"slab_{el}_r{amp:.2f}_{k}", rattle(isolated(s15, el), amp))
for D in (2, 3, 4, 6, 8, 10, 15):
    for k in range(10):
        emit(f"stack_D{D}_r{k}", rattle(stack(A["Al"], A["Pt"], float(D)), 0.05))
for D in (1.0, 1.5):
    for k in range(5):
        emit(f"contact_D{D:.1f}_r{k}", rattle(stack(A["Al"], A["Pt"], D), 0.05))
for D in (2, 3, 4, 6, 8, 10, 12, 15, 18, 20, 25, 30):
    s = stack(A["Al"], A["Pt"], float(D))
    emit(f"ref_stack_D{D}", s, labels=True)
    for el in ("Al", "Pt"):
        emit(f"ref_iso{el}_D{D}", isolated(s, el), labels=True)
s30 = stack(A["Al"], A["Pt"], 30.0)
for el in ("Al", "Pt"):
    n0 = NVAL[el] * 20
    for q in (-0.15, -0.05, 0.05, 0.15, 0.30):
        emit(f"chg_iso{el}_q{q:+.2f}", isolated(s30, el), labels=True, nelect=n0 - q)
open("data_dirs.txt", "w").write("\n".join(dirs) + "\n")
print(len(dirs), "dirs; KSPACING", KS)
