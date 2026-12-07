"""X23: isolated-layer inputs for candidate layers (EXPERIMENTS "X23"). PS1 method; adds anion layers and spin-polarised variants."""
import csv, os, re
import numpy as np
from pymatgen.core import Structure, Lattice
HERE = os.path.dirname(os.path.abspath(__file__)); DFT = os.path.join(HERE, "..")
S1 = os.path.join(HERE, "../../manuscripts/paperB_modular_1111/data/database_S1.csv")
VAC = 22.0
CAT = {"Bi2O2": ("Bi", "O"), "Pb2F2": ("Pb", "F"), "La2O2": ("La", "O"), "Y2O2": ("Y", "O")}
TM = ("Fe", "Co", "Ni", "Pd", "Cr")
ground = {r["compound"]: r["ground"].rstrip("*") for r in csv.DictReader(open(S1))}
INCAR = open(os.path.join(DFT, "X4_validation/LaFeAsO/D+15.00_cation/INCAR")).read()
def source(cmp):
    for ph in ("P1_core_phonon", "P2_ext_phonon", "P3_novel_phonon"):
        p = os.path.join(DFT, ph, cmp, "tight_relax", "CONTCAR")
        if os.path.exists(p): return p
    for g in ("G1_grid", "G2_grid", "G3_grid"):
        p = os.path.join(DFT, g, "_contcars", cmp, ground[cmp], "CONTCAR")
        if os.path.exists(p): return p
    raise FileNotFoundError(cmp)
def cut(st, keep):
    c = st.lattice.c; z = np.array([st[i].frac_coords[2] for i in keep]) * c
    zs = np.sort(z % c); gaps = np.diff(np.concatenate([zs, [zs[0] + c]])); k = int(np.argmax(gaps)); z0 = zs[(k + 1) % len(zs)]
    zu = (z - z0) % c; thick = zu.max(); assert thick < 4.6, thick
    m = st.lattice.matrix.copy(); m[2] = [0, 0, thick + VAC]
    order = sorted(range(len(keep)), key=lambda j: (st[keep[j]].specie.symbol not in TM and st[keep[j]].specie.symbol not in ("Bi", "Pb", "La", "Y"), st[keep[j]].specie.symbol))
    cart = [np.array([*st[keep[j]].coords[:2], zu[j] + VAC / 2]) for j in order]
    return Structure(Lattice(m), [st[keep[j]].specie for j in order], cart, coords_are_cartesian=True), thick
JOBS = [("ORACLE_LaFeAsO_X4D15_anion", "X4:anion", "anion", "NM")]
for c in ("Pb2F2_Ni2As2", "Y2O2_Ni2As2", "La2O2_Pd2As2", "Pb2F2_Pd2As2", "Y2O2_Co2As2", "Bi2O2_Co2As2", "Bi2O2_Cr2As2", "Bi2O2_Fe2As2", "Pb2F2_Cr2Si2", "Pb2F2_Fe2Bi2"):
    JOBS.append((c + "_anion_NM", c, "anion", "NM"))
for c, o in (("Y2O2_Co2As2", "FM"), ("Bi2O2_Cr2As2", "checker"), ("Pb2F2_Cr2Si2", "FM"), ("Pb2F2_Fe2Bi2", "FM")):
    assert ground[c] == o, (c, ground[c]); JOBS.append((f"{c}_anion_{o}", c, "anion", o))
for c in ("Bi2O2_Co2As2", "Bi2O2_Cr2As2", "Bi2O2_Fe2As2", "Pb2F2_Ni2As2"):
    JOBS.append((c + "_cation_NM", c, "cation", "NM"))
rows = []
for name, cmp, kind, order in JOBS:
    src = os.path.join(DFT, "X4_validation/LaFeAsO/D+15.00_anion/POSCAR") if cmp.startswith("X4") else source(cmp)
    st = Structure.from_file(src)
    catsp = ("La", "O") if cmp.startswith("X4") else CAT[cmp.split("_")[0]]
    keep = [i for i, s in enumerate(st) if (s.specie.symbol in catsp) == (kind == "cation")]
    lay, thick = cut(st, keep)
    inc = INCAR.replace("X4_LaFeAsO_cation_D+15.00", f"X23_{name}")
    mm = ""
    if order != "NM":
        sg = []
        for s in lay:
            if s.specie.symbol in TM:
                f = s.frac_coords; n = int(round(2 * f[0])) + int(round(2 * f[1]))
                assert abs(2 * f[0] - round(2 * f[0])) < 0.02 and abs(2 * f[1] - round(2 * f[1])) < 0.02, f
                sg.append(3.0 * (1 if order == "FM" else (-1) ** n))
            else: sg.append(0.0)
        if order == "checker" and sum(1 for x in sg if x) == 2:      # primitive cell: the two TM atoms are nearest neighbours
            k = [i for i, x in enumerate(sg) if x]; sg[k[1]] = -3.0
        if order == "checker": assert abs(sum(sg)) < 1e-9
        mm = " ".join(f"{x:g}" for x in sg)
        inc = re.sub(r"(?m)^(\s*ISPIN\s*=\s*)1", r"\g<1>2", inc) + f"   MAGMOM  = {mm}\n"
        assert "ISPIN   = 2" in inc
    d = os.path.join(HERE, name); os.makedirs(d, exist_ok=True)
    lay.to(filename=os.path.join(d, "POSCAR"), fmt="poscar"); open(os.path.join(d, "INCAR"), "w").write(inc)
    rows.append(dict(name=name, layer=("FeAs" if cmp.startswith("X4") else cmp.split("_")[kind == "anion"]), kind=kind, order=order, source=os.path.relpath(src, DFT), formula=lay.composition.formula.replace(" ", ""),
                     thickness_A=round(thick, 3), a=round(lay.lattice.a, 4), b=round(lay.lattice.b, 4), c=round(lay.lattice.c, 3), magmom=mm))
with open(os.path.join(HERE, "inputs_manifest.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for r in rows: print(r["name"], r["layer"], r["formula"], r["thickness_A"], r["a"], r["b"], r["magmom"])
