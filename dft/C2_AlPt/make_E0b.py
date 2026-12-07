"""C2-E0b convergence: stack D6, isolated Al and Pt slabs (same cell); ENCUT 400/500/600 at KSPACING 0.15, KSPACING 0.20/0.12 at 500."""
import os
from ase.io import write
from make_stack import stack, isolated
A_AL, A_PT = 4.0394, 3.9676                                  # E0a PBE
INC = """# C2-E0b single point (PBE, NM, no U)
   SYSTEM  = {tag}
   PREC    = Accurate
   ENCUT   = {enc}
   LREAL   = .FALSE.
   LASPH   = .TRUE.
   GGA     = PE
   ISTART  = 0
   ICHARG  = 2
   ALGO    = Normal
   NELM    = 200
   ISMEAR  = 1
   SIGMA   = 0.10
   KSPACING = {ks}
   KGAMMA  = .TRUE.
   ISPIN   = 1
   IBRION  = -1
   NSW     = 0
   EDIFF   = 1E-6
   LVHAR   = .TRUE.
   LCHARG  = .TRUE.
   LWAVE   = .FALSE.
   NCORE   = 4
   KPAR    = 2
"""
s = stack(A_AL, A_PT, 6.0)
structs = {"stack": s, "isoAl": isolated(s, "Al"), "isoPt": isolated(s, "Pt")}
settings = [(400, 0.15), (500, 0.15), (600, 0.15), (500, 0.20), (500, 0.12)]
dirs = []
for nm, at in structs.items():
    for enc, ks in settings:
        d = f"E0b/{nm}_E{enc}_K{ks:.2f}"; os.makedirs(d, exist_ok=True)
        write(f"{d}/POSCAR", at, format="vasp", direct=True, sort=True)
        open(f"{d}/INCAR", "w").write(INC.format(tag=d.replace("/", "_"), enc=enc, ks=ks)); dirs.append(d)
open("E0b_dirs.txt", "w").write("\n".join(dirs) + "\n"); print(len(dirs), "dirs")
