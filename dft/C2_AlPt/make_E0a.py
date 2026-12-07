"""C2-E0a: PBE bulk fcc relaxation of Al and Pt (EXPERIMENTS 'C2-E0 ... PRE-REGISTRATION')."""
import os
from ase.build import bulk
from ase.io import write
A0 = {"Al": 4.04, "Pt": 3.97}                      # starting guesses only; relaxed with ISIF 3
INCAR = """# C2-E0a bulk relax (PBE, no U, NM)
   SYSTEM  = C2_E0a_{el}
   PREC    = Accurate
   ENCUT   = 600
   LREAL   = .FALSE.
   LASPH   = .TRUE.
   GGA     = PE
   ISMEAR  = 1
   SIGMA   = 0.10
   KSPACING = 0.12
   KGAMMA  = .TRUE.
   ISPIN   = 1
   EDIFF   = 1E-7
   IBRION  = 2
   ISIF    = 3
   NSW     = 40
   EDIFFG  = -0.002
   LWAVE   = .FALSE.
   LCHARG  = .FALSE.
   NCORE   = 4
"""
for el, a in A0.items():
    d = f"E0a_bulk/{el}"; os.makedirs(d, exist_ok=True)
    write(f"{d}/POSCAR", bulk(el, "fcc", a=a), format="vasp", direct=True)
    open(f"{d}/INCAR", "w").write(INCAR.format(el=el))
print("ok")
