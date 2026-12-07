"""X21: layer pairs never seen together in training, built from the four trained layers (protocol mlip/X21_unseen_pairs_protocol.md).
Layer A | layer B in a common in-plane cell (mean of the two parent cells), both gaps equal to g; rigid layers (parent z, parent in-plane fractions).
Writes <pair>/g<gg.gg>/{stack,A,B}/{POSCAR,INCAR}; INCAR = X2 settings (NM, PBE, LVHAR, CHGCAR)."""
import os, json, numpy as np
from ase import Atoms
from ase.io import read, write
SRC = {"La": "../E1b_LaFeAsO_stripe_noD3/results/run3/CONTCAR", "Ca": "../E3_CaFeAsF_PREP/results/stripe/run2/CONTCAR"}
CATEL = {"La", "O", "Ca", "F"}
PAIRS = {"LaO_FeAsCa": (("La", "cat"), ("Ca", "an")),                 # control: trained chemistry, strained, foreign FeAs geometry
         "LaO_CaF": (("La", "cat"), ("Ca", "cat")),                    # pair never seen together
         "LaO_FeAs_CaF": (("La", "cat"), ("La", "an"), ("Ca", "cat"))}  # three subsystems, never seen together
GAPS = [6.84, 9.34, 14.34]          # = the trained-family gaps at D = 10, 15, 25 (LaFeAsO)
INCAR = open("../X2_physics_probe/make_inputs.py").read().split('INCAR = """')[1].split('"""')[0]
cm = lambda v, c: (np.angle(np.mean(np.exp(2j * np.pi * v / c))) / (2 * np.pi) * c) % c


def layer(parent, kind):
    at = read(SRC[parent]); c = at.cell.lengths()[2]; sym = np.array(at.get_chemical_symbols())
    keep = np.array([(s in CATEL) == (kind == "cat") for s in sym]); f = at.get_scaled_positions()[keep]; z = at.positions[keep, 2] % c
    z0 = cm(z, c); zr = (z - z0 + c / 2) % c - c / 2
    return dict(sym=list(sym[keep]), fxy=f[:, :2] % 1.0, zr=zr, cell=at.cell.array[:2, :2].copy())


meta = {}
for name, spec in PAIRS.items():
    Ls = [layer(*x) for x in spec]; ab = sum(L["cell"] for L in Ls) / len(Ls); ts = [np.ptp(L["zr"]) for L in Ls]
    for g in GAPS:
        c = sum(ts) + len(Ls) * g; cell = np.zeros((3, 3)); cell[:2, :2] = ab; cell[2, 2] = c
        pos, sym, idx, zb = [], [], [], 0.0                                  # zb = bottom plane of the current layer
        for L, t in zip(Ls, ts):
            i0 = len(sym)
            for f, zr in zip(L["fxy"], L["zr"]): pos.append(list(f @ ab) + [zb + zr - L["zr"].min()])
            sym += L["sym"]; idx.append(list(range(i0, len(sym)))); zb += t + g
        st = Atoms(sym, positions=pos, cell=cell, pbc=True); zz = st.positions[:, 2]
        for k in range(len(Ls)):
            nxt = idx[(k + 1) % len(Ls)]; gk = (zz[nxt].min() - zz[idx[k]].max()) % c
            assert abs(gk - g) < 1e-8, (name, g, gk)
        for tag, ii in [("stack", list(range(len(st))))] + [(f"L{k}", ii) for k, ii in enumerate(idx)]:
            d = f"{name}/g{g:05.2f}/{tag}"; os.makedirs(d, exist_ok=True)
            write(f"{d}/POSCAR", st[ii], format="vasp", direct=True, sort=False)
            open(f"{d}/INCAR", "w").write(INCAR.format(sys=f"X21_{name}_g{g:.2f}_{tag}"))
        strain = [[float(np.linalg.norm(ab[i]) / np.linalg.norm(L["cell"][i]) - 1) for i in (0, 1)] for L in Ls]
        meta[f"{name}/g{g:05.2f}"] = dict(idx=idx, c=c, A=float(abs(np.linalg.det(ab))), g=g, t=[float(t) for t in ts], strain=strain,
                                         formula=st.get_chemical_formula(), layers=[list(x) for x in spec])
        print(name, g, st.get_chemical_formula(), f"c={c:.2f}", "strain", np.round(strain, 3).tolist())
json.dump(meta, open("x21_meta.json", "w"), indent=1)
