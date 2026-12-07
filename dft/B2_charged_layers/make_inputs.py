"""B2-DFT (EXPERIMENTS 'B2-DFT ... PRE-REGISTRATION'): charged isolated layers.
X4 D+30 geometries and INCAR unchanged + NELECT = N0 - q (q > 0: electrons removed); vacuum check La4O4 q = +-0.15 in D+15 cell."""
import os, re, shutil
X4 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "X4_validation")
N0 = {"cation": {"LaFeAsO": 68, "CaFeAsF": 68}, "anion": {"LaFeAsO": 76, "CaFeAsF": 76}}
QS = [-0.30, -0.15, -0.05, +0.05, +0.15, +0.30]
jobs = [(c, l, "D+30.00", q) for c in ("LaFeAsO", "CaFeAsF") for l in ("cation", "anion") for q in QS]
jobs += [("LaFeAsO", "cation", "D+15.00", q) for q in (-0.15, +0.15)]
dirs = []
for comp, layer, D, q in jobs:
    src = os.path.join(X4, comp, f"{D}_{layer}")
    d = f"{comp}_{layer}_{D}_q{q:+.2f}"
    os.makedirs(d, exist_ok=True)
    shutil.copy(os.path.join(src, "POSCAR"), d)
    inc = open(os.path.join(src, "INCAR")).read()
    inc = re.sub(r"SYSTEM\s*=.*", f"SYSTEM  = B2_{comp}_{layer}_{D}_q{q:+.2f}", inc)
    inc = inc.replace("# X2 physics probe", "# B2 charged isolated layer (from X4 INCAR, unchanged except NELECT); X2 physics probe")
    inc += f"   NELECT  = {N0[layer][comp] - q:.4f}   # q = {q:+.2f} e/cell (uniform compensating background)\n"
    open(os.path.join(d, "INCAR"), "w").write(inc)
    dirs.append(d)
open("dirs.txt", "w").write("\n".join(dirs) + "\n")
print(len(dirs), "dirs")
