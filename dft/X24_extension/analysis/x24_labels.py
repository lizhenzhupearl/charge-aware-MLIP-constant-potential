"""X24 level labels in the B2 format (dft/B2_charged_layers/b2_labels.py, same definitions, copied):
W(q) = E_F - V(z_vac), V = planar LOCPOT (G = 0 dropped), z_vac = circular mean of the layer's atomic z + c/2.
q = 0 from ref/D+30.00_<layer>, q != 0 from label/<layer>_D+30.00_q<q>. Adds field "poscar" (path relative to the json file's
directory on the GPU server: x24_label_poscars/<tag>/POSCAR) and "exclude" (approved 2026-11-13: Bi2O2 layer of Bi2O2_Fe2Bi2 at q = -0.15,
Janak deviation > 20 meV). Writes x24_b2_labels.json and copies the POSCARs into x24_label_poscars/."""
import glob, json, os, re, shutil
import numpy as np
from ase.io import read
H = os.path.dirname(os.path.abspath(__file__)); X = os.path.join(H, ".."); P = os.path.join(X, "planar")
cm = lambda v, c: (np.angle(np.mean(np.exp(2j * np.pi * v / c))) / (2 * np.pi) * c) % c
COMPS = ["Bi2O2_Cr2As2", "Bi2O2_Fe2Bi2", "Pb2F2_Ni2As2", "Pb2F2_Cr2Si2", "Y2O2_Co2As2", "La2O2_Pd2As2"]
EXCL = {"Bi2O2_Fe2Bi2_cation_D+30.00_q-0.15"}
def load(f):
    V = np.loadtxt(f"{P}/{f}.V"); hdr = open(f"{P}/{f}.V").readline()
    c = float(re.search(r"c=([\d.]+)", hdr).group(1)); vol = float(re.search(r"V=([\d.]+)", hdr).group(1))
    ef = float(open(f"{P}/{f}.efermi").read().split()[2]); E = float(open(f"{P}/{f}.toten").read().split()[4])
    return V, c, vol, ef, E
lab = {}
for comp in COMPS:
    for layer in ("cation", "anion"):
        for q in (-0.30, -0.15, -0.05, 0.0, 0.05, 0.15, 0.30):
            f = f"{comp}_ref_D+30.00_{layer}" if q == 0 else f"{comp}_label_{layer}_D+30.00_q{q:+.2f}"
            src = os.path.join(X, comp, "ref", f"D+30.00_{layer}") if q == 0 else os.path.join(X, comp, "label", f"{layer}_D+30.00_q{q:+.2f}")
            t = f"{comp}_{layer}_D+30.00_q{q:+.2f}"
            at = read(os.path.join(src, "POSCAR")); V, c, vol, ef, E = load(f)
            assert abs(c - at.cell.lengths()[2]) < 1e-3, (t, c, at.cell.lengths()[2])
            nz = len(V); z = np.arange(nz) * c / nz; A = vol / c
            zc = cm(at.positions[:, 2] % c, c); zv = (zc + c / 2) % c
            W = ef - float(np.interp(zv, z, V, period=c)); Fc = ef - float(np.interp(zc, z, V, period=c))
            os.makedirs(os.path.join(H, "x24_label_poscars", t), exist_ok=True)
            shutil.copy(os.path.join(src, "POSCAR"), os.path.join(H, "x24_label_poscars", t, "POSCAR"))
            lab[t] = dict(tag=t, comp=comp, layer=layer, D="D+30.00", q=q, E=E, E_F=ef, W_label=W, F_centre=Fc, zc=zc, c=c, A=A,
                          poscar=f"x24_label_poscars/{t}/POSCAR", exclude=t in EXCL)
summ = {}
for comp in COMPS:
    for layer in ("cation", "anion"):
        rs = sorted([r for r in lab.values() if r["comp"] == comp and r["layer"] == layer], key=lambda r: r["q"])
        q = np.array([r["q"] for r in rs]); E = np.array([r["E"] for r in rs]); W = np.array([r["W_label"] for r in rs]); ef = np.array([r["E_F"] for r in rs])
        dEdq = np.polyval(np.polyder(np.polyfit(q, E, 3)), q); jan = {f"{a:+.2f}": round(1000 * float(b), 1) for a, b in zip(q, dEdq + ef)}
        summ[f"{comp}_{layer}"] = dict(q=q.tolist(), W=W.tolist(), janak_meV=jan)
        print(f"{comp:13s} {layer:7s} W: " + " ".join(f"{w:+.3f}" for w in W) + "   Janak meV: " + " ".join(f"{v:+.0f}" for v in jan.values()))
json.dump(dict(labels=lab, summary=summ), open(os.path.join(H, "x24_b2_labels.json"), "w"), indent=1)
print(len(lab), "labels;", sum(r["exclude"] for r in lab.values()), "excluded")
