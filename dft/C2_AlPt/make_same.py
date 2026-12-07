"""C2 round-3 control (EXPERIMENTS 'same-metal control, PRE-REGISTRATION'): M|M stacks with the Al|Pt stack geometry,
upper block's element/spacing swapped; isolated lower/upper slabs in the same cell."""
import os, re
import numpy as np
from ase.build import fcc111
from ase.io import read, write
from make_stack import stack

A = {"Al": 4.0394, "Pt": 3.9676}; NL = 5


def stack2(lo, hi, D, nl=NL, size=2):
    a_c = 0.5 * (A["Al"] + A["Pt"])                               # in-plane cell of the Al|Pt stack, always
    col = fcc111("Al", size=(size, size, 2 * nl), a=a_c, vacuum=0.0, orthogonal=False)
    layer = 2 * nl - col.get_tags(); d_lo, d_hi = A[lo] / np.sqrt(3), A[hi] / np.sqrt(3)
    z = np.where(layer < nl, layer * d_lo, (nl - 1) * d_lo + D + (layer - nl) * d_hi)
    col.set_chemical_symbols([lo if L < nl else hi for L in layer])
    pos = col.get_positions(); pos[:, 2] = z; col.set_positions(pos)
    cell = col.get_cell(); cell[2] = [0, 0, (nl - 1) * (d_lo + d_hi) + 2 * D]; col.set_cell(cell); col.set_pbc(True)
    col.positions[:, 2] += 0.5 * D
    return col, layer < nl


for D in (15.0, 25.0):                                            # unit test: identical to make_stack for Al|Pt
    a, b = stack(A["Al"], A["Pt"], D), stack2("Al", "Pt", D)[0]
    assert a.get_chemical_symbols() == b.get_chemical_symbols() and np.allclose(a.positions, b.positions) and np.allclose(a.cell, b.cell)
print("unit test passed: stack2(Al, Pt) == make_stack.stack")

INC = open("data/ref_stack_D15/INCAR").read()
DAMP = "   NELM    = 400\n   AMIX    = 0.05         # production D25 damped Kerker mixing\n   BMIX    = 0.0001\n   AMIN    = 0.01\n"
dirs = []


def emit(tag, at, D, extra=""):
    d = f"same/{tag}"; os.makedirs(d, exist_ok=True); write(f"{d}/POSCAR", at, format="vasp", direct=True, sort=True)
    inc = re.sub(r"SYSTEM  = \S+", f"SYSTEM  = {tag}", INC).replace("LVHAR   = .TRUE.", "LVHAR   = .FALSE.").replace("LCHARG  = .TRUE.", "LCHARG  = .FALSE.")
    if D == 25: inc = inc.replace("   NELM    = 250\n", "") + DAMP
    open(f"{d}/INCAR", "w").write(inc + extra); dirs.append(d)


for M in ("Al", "Pt"):
    for D in (15, 25):
        st, lo = stack2(M, M, float(D))
        emit(f"stack_{M}{M}_D{D}", st, D)
        emit(f"iso_{M}{M}_lo_D{D}", st[np.where(lo)[0]], D)
        emit(f"iso_{M}{M}_hi_D{D}", st[np.where(~lo)[0]], D)
open("same_dirs.txt", "w").write("\n".join(dirs) + "\n")
for d in dirs:
    at = read(f"{d}/POSCAR"); print(f"{d:28s} {at.get_chemical_formula():6s} c={at.cell[2,2]:.3f}  {open(d+'/INCAR').read().count('AMIX')=}")
