"""C2 MLIP data (protocol mlip/C2_metal_slabs_protocol.md 'C2 MLIP training with error-source separation', §C-§D).
Inputs: mlip_data/c2_raw.json (extract.py), C2_dft_analysis.json (Q, delta, g, A), planar_diag/ + planar_data/ (W labels).
Outputs (mlip_data/out/):
  raw/{train,valid,test}.xyz   raw VASP TOTEN
  corr/{train,valid,test}.xyz  E_corr = TOTEN - sum_slabs e_M(v)  (§C; same split, same forces)
  m2_labels_c2.json            label stacks D6/8/10/15 (+ isolated partners), x15_r1_m2 format
  b2_labels_c2.json            W(q) of the D10-cell charged slabs (q = 0: ref_iso*_D10)
  e_curve.json                 e_M(v) used by the correction, and per-config corrections
Molecule ids: Al = 0 ('cation' layer, donates electrons), Pt = 1."""
import json, os, re
import numpy as np
from ase import Atoms
from ase.io import write, read

H = os.path.dirname(os.path.abspath(__file__)); B = os.path.dirname(H); O = os.path.join(H, "out")
A_LAT = {"Al": 4.0394, "Pt": 3.9676}; T = {el: 4 * a / np.sqrt(3) for el, a in A_LAT.items()}   # 5-layer slab thickness
MOL = {"Al": 0, "Pt": 1}
raw = json.load(open(os.path.join(H, "c2_raw.json")))
bad = {k: v["error"] for k, v in raw.items() if "error" in v}
print("excluded (not converged / error):", bad)
raw = {k[5:]: v for k, v in raw.items() if "error" not in v}               # key without 'data/'
cm = lambda v, c: (np.angle(np.mean(np.exp(2j * np.pi * v / c))) / (2 * np.pi) * c) % c

# ---------------------------------------------------------------- §C correction curve e_M(v) from the production isolated slabs
curve = {}
for el in ("Al", "Pt"):
    pts = sorted((np.array(r["cell"])[2, 2] - T[el], r["TOTEN"]) for k, r in raw.items() if re.fullmatch(rf"ref_iso{el}_D\d+", k))
    v = np.array([p[0] for p in pts]); E = np.array([p[1] for p in pts])
    curve[el] = (v, E - E[-1])
    print(f"e_{el}(v): v {v.min():.1f}-{v.max():.1f} A, e(13.2) = {1000 * curve[el][1][0]:.2f} meV ({len(v)} points)")
e = lambda el, v: float(np.interp(v, *curve[el]))                           # clamps at both ends (protocol §C)


def kind(k):
    for pat, t in ((r"bulk_(Al|Pt)_", "bulk"), (r"slab_(Al|Pt)_", "slab"), (r"stack_D(\d+)_r\d+", "stack"), (r"contact_D([\d.]+)_r\d+", "contact"),
                   (r"ref_stack_D(\d+)", "ref_stack"), (r"ref_iso(Al|Pt)_D(\d+)", "ref_iso"), (r"chg_iso", "charged")):
        m = re.match(pat, k)
        if m: return t, m.groups()
    raise ValueError(k)


def correction(k, r):
    t, g = kind(k); c = np.array(r["cell"])[2, 2]
    if t == "bulk": return 0.0
    if t == "slab": return e(g[0], c - T[g[0]])
    if t in ("stack", "contact", "ref_stack"): D = float(g[0]); return e("Al", D) + e("Pt", D)
    if t == "ref_iso": return e(g[0], c - T[g[0]])
    raise ValueError(k)


# ---------------------------------------------------------------- split (§D)
rng = np.random.default_rng(2026102801)
rattled = sorted(k for k in raw if kind(k)[0] in ("bulk", "slab", "stack", "contact"))
perm = rng.permutation(len(rattled)); nval = int(round(0.1 * len(rattled)))
valid = {rattled[i] for i in perm[:nval]}
TRAIN_D, TEST_D, LABEL_D = (2, 3, 4, 6, 8, 10, 15), (12, 18, 20, 25), (6, 8, 10, 15)
split = {}
for k in raw:
    t, g = kind(k)
    if t == "charged": continue
    if t in ("bulk", "slab", "stack", "contact"): split[k] = "valid" if k in valid else "train"
    else:
        D = int(g[-1])
        split[k] = "train" if D in TRAIN_D else "test" if D in TEST_D else None
split = {k: s for k, s in split.items() if s}
print({s: sum(v == s for v in split.values()) for s in ("train", "valid", "test")})


def name(k):
    t, g = kind(k)
    if t == "ref_stack": return f"C2/AlPt/D{float(g[0]):+06.2f}"
    if t == "ref_iso": return f"C2/AlPt/D{float(g[1]):+06.2f}_{'cation' if g[0] == 'Al' else 'anion'}"
    return f"C2/{k}"


corr_log = {}
for variant in ("raw", "corr"):
    os.makedirs(f"{O}/{variant}", exist_ok=True)
    frames = {"train": [], "valid": [], "test": []}
    for k in sorted(split):
        r = raw[k]; at = Atoms(r["symbols"], positions=r["positions"], cell=r["cell"], pbc=True)
        dE = correction(k, r) if variant == "corr" else 0.0
        if variant == "corr": corr_log[k] = 1000 * dE
        at.info.update(REF_energy=r["TOTEN"] - dE, config_type=kind(k)[0], compound="AlPt", source="C2", name=name(k),
                       total_charge=0.0, fermi_level=0.0, external_field=np.zeros(3))
        at.arrays["REF_forces"] = np.array(r["forces"]); at.arrays["molID"] = np.array([MOL[s] for s in r["symbols"]])
        frames[split[k]].append(at)
    for s, fr in frames.items():
        write(f"{O}/{variant}/{s}.xyz", fr, format="extxyz")
    print(variant, {s: len(f) for s, f in frames.items()})

# ---------------------------------------------------------------- self-check of the correction on the Al|Pt E_int (protocol §C error budget)
an = {s["D"]: s for s in json.load(open(os.path.join(B, "C2_dft_analysis.json")))["stacks"]}
print("corrected E_int - (-1/2 Q dmu) (meV): expected about -7 +- 2 at D >= 15")
for D in (8, 10, 12, 15, 18, 20, 25):
    s, a, p = (raw[f"ref_stack_D{D}"], raw[f"ref_isoAl_D{D}"], raw[f"ref_isoPt_D{D}"])
    Ei = 1000 * ((s["TOTEN"] - correction(f"ref_stack_D{D}", s)) - (a["TOTEN"] - correction(f"ref_isoAl_D{D}", a))
                 - (p["TOTEN"] - correction(f"ref_isoPt_D{D}", p)))
    print(f"  D{D:2d}: raw rem {an[D]['rem']:+6.1f}  corrected E_int {Ei:7.1f}  -1/2QDmu {an[D]['ct']:6.1f}  corrected rem {Ei - an[D]['ct']:+6.1f}")

# ---------------------------------------------------------------- labels
h_c, h_a = 2 * A_LAT["Al"] / np.sqrt(3), 2 * A_LAT["Pt"] / np.sqrt(3)
stacks = {}
for D in LABEL_D:
    s = an[D]; n = f"C2/AlPt/D{float(D):+06.2f}"
    stacks[n] = dict(comp="AlPt", D=D, iso_cation=n + "_cation", iso_anion=n + "_anion", Q_ind=s["Q"], delta_ind=s["delta"],
                     h_c=h_c, h_a=h_a, g=s["g"], A=s["A"], P_ref=0.5 * s["Q"] * (h_c + h_a + s["delta"]))
    for nn in (n, n + "_cation", n + "_anion"):
        assert any(raw_name == nn for raw_name in map(name, split)) and split[[k for k in split if name(k) == nn][0]] == "train", nn
json.dump(dict(stacks=stacks, excluded=[], formula={}), open(f"{O}/m2_labels_c2.json", "w"), indent=1)


def W(P, t, poscar):
    V = np.loadtxt(f"{B}/{P}/{t}.V"); c = float(re.search(r"c=([\d.]+)", open(f"{B}/{P}/{t}.V").readline()).group(1))
    ef = float(open(f"{B}/{P}/{t}.efermi").read().split()[2]); at = read(poscar); z = np.arange(len(V)) * c / len(V)
    return ef - float(np.interp((cm(at.positions[:, 2] % c, c) + c / 2) % c, z, V, period=c))


b2 = []
for el in ("Al", "Pt"):
    geo = lambda pc: (lambda a: dict(symbols=a.get_chemical_symbols(), positions=a.positions.tolist(), cell=a.cell.array.tolist()))(read(pc))
    b2.append(dict(el=el, q=0.0, poscar=f"data/ref_iso{el}_D10/POSCAR", W=W("planar_data", f"data_ref_iso{el}_D10", f"{B}/data/ref_iso{el}_D10/POSCAR"),
                   **geo(f"{B}/data/ref_iso{el}_D10/POSCAR")))
    for q in (-0.15, -0.05, 0.05, 0.15, 0.30):
        d = f"diag/chg10_iso{el}_q{q:+.2f}"
        b2.append(dict(el=el, q=q, poscar=f"{d}/POSCAR", W=W("planar_diag", d.replace("/", "_"), f"{B}/{d}/POSCAR"), **geo(f"{B}/{d}/POSCAR")))
json.dump(dict(labels=b2, note="W = E_F - V(slab centre + c/2), D10 cell (c = 38.5 A); q in e per cell; held-out q = +0.15"),
          open(f"{O}/b2_labels_c2.json", "w"), indent=1)
for r in b2: print(f"  W {r['el']} q {r['q']:+.2f}: {r['W']:.3f} eV")
json.dump(dict(curve={el: [list(map(float, v)), list(map(float, E))] for el, (v, E) in curve.items()}, corrections_meV=corr_log),
          open(f"{O}/e_curve.json", "w"), indent=1)

# ---------------------------------------------------------------- E0s by least squares on the raw training set (§D)
tr = read(f"{O}/raw/train.xyz", ":")
X = np.array([[sum(s == el for s in a.get_chemical_symbols()) for el in ("Al", "Pt")] for a in tr]); y = np.array([a.info["REF_energy"] for a in tr])
E0 = np.linalg.lstsq(X, y, rcond=None)[0]
json.dump({"13": float(E0[0]), "78": float(E0[1])}, open(f"{O}/E0s.json", "w"))
print("E0s (LS, raw train):", dict(Al=round(E0[0], 5), Pt=round(E0[1], 5)))
