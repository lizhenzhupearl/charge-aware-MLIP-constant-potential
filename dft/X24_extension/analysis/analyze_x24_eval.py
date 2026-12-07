"""X24 evaluation pairings: DFT reference Q and Delta mu (same definitions as analyze_x24.py, functions copied), then scoring of the
frozen model predictions against them (rules fixed in EXPERIMENTS 2026-11-13 18:05 SGT, before any test DFT value was read).
Planar averages from planar_eval.pbs in ../planar_eval. Predictions: mlip/x24_code/frozen_predictions/*.x24_eval.json.
Writes x24_eval_dft.json and x24_eval_scores.json."""
import os, json, glob, numpy as np
from ase.io import read
H = os.path.dirname(os.path.abspath(__file__)); X = os.path.join(H, ".."); P = os.path.join(X, "planar_eval")
FP = os.path.join(H, "..", "..", "..", "mlip", "x24_code", "frozen_predictions")
DS = [6, 10, 15]
def load(fn):
    l = open(fn).read().split("\n"); return float(l[0].split("c=")[1].split()[0]), np.array([float(x) for x in l[1:] if x.strip()])
def ef(fn):
    s = open(fn).read().strip(); return float(s.split(":")[1].split()[0]) if s else np.nan
def cm(zz, c): return (np.angle(np.mean(np.exp(2j * np.pi * zz / c))) / (2 * np.pi) * c) % c
def mu_layer(tag, pos):
    c, V = load(f"{P}/{tag}.V"); nz = len(V); z = np.arange(nz) * c / nz; zz = pos % c
    dist = np.min(np.abs((z[:, None] - zz[None, :] + c / 2) % c - c / 2), axis=1); far = dist >= dist.max() - 0.5
    return ef(f"{P}/{tag}.efermi") - V[far].mean(), float(np.ptp(V[far]))
def pairing(which, comp, D):
    b = f"eval_{which}/{comp}/D+{D:05.2f}"; tg, tc, ta = (f"{b}_{k}".replace("/", "_") for k in ("stack", "cation", "anion"))
    conv = [open(f"{P}/{t}.conv").read().strip() for t in (tg, tc, ta)]
    c, ps = load(f"{P}/{tg}.rho"); _, pc = load(f"{P}/{tc}.rho"); _, pa = load(f"{P}/{ta}.rho")
    nz = len(ps); dz = c / nz; z = np.arange(nz) * dz; dl = (ps - pc - pa) / c
    at = read(f"{X}/{b}_stack/POSCAR"); zz = at.positions[:, 2] % c; A = float(np.linalg.norm(np.cross(at.cell[0], at.cell[1])))
    catz, anz = zz[:8], zz[8:]; zcat, zan = cm(catz, c), cm(anz, c)
    rel = lambda v, z0: (v - z0 + c / 2) % c - c / 2
    cl, ch = rel(catz, zcat).min(), rel(catz, zcat).max(); al, ah = rel(anz, zan).min(), rel(anz, zan).max()
    o = []
    for side in (+1, -1):
        edge = zcat + (ch if side == 1 else cl); g = (((zan + al) - edge) % c) if side == 1 else ((edge - (zan + ah)) % c); zmid = (edge + side * g / 2) % c
        def seg(z0, z1, s):
            L = ((z1 - z0) * s) % c; t = np.arange(0, L, dz); y = np.interp((z0 + s * t) % c, np.r_[z, c], np.r_[dl, dl[0]])
            return -np.sum(y) * dz, (np.sum(t * y) / np.sum(y) if abs(np.sum(y)) > 1e-9 else np.nan), L
        qc, cc, Lc = seg(zcat, zmid, side); qa, ca, La = seg(zan, zmid, -side)
        o.append(dict(g=g, qc=qc, d=g - ((Lc - cc) + (La - ca))))
    Q = sum(x["qc"] for x in o); g = np.mean([x["g"] for x in o]); d = np.mean([x["d"] for x in o])
    mc, vc = mu_layer(tc, read(f"{X}/{b}_cation/POSCAR").positions[:, 2]); ma, va = mu_layer(ta, read(f"{X}/{b}_anion/POSCAR").positions[:, 2])
    dphi = Q * 180.95 * (g - d) / (2 * A)
    return dict(D=D, g=g, Q=Q, delta=d, mu_cat=mc, mu_an=ma, dmu=mc - ma, dphi=dphi, ratio=dphi / (mc - ma), conv=conv, vflat=max(vc, va), A=A)
dft = {}
for which in ("valid", "test"):
    for comp in sorted(os.listdir(f"{X}/eval_{which}")):
        dft[comp] = dict(set=which, rows=[pairing(which, comp, D) for D in DS])
json.dump(dft, open(os.path.join(H, "x24_eval_dft.json"), "w"), indent=1, default=float)
print("DFT reference (capacitor ratio = Q(g-delta)/(2 eps0 A) / dmu_iso; conv stack/cat/an)")
for comp, v in dft.items():
    print(f"{v['set']:5s} {comp:13s} " + "  ".join(f"D{r['D']:2d} Q {r['Q']:+.4f} dmu {r['dmu']:+.3f} cap {r['ratio']:.2f} {''.join(r['conv'])}" for r in v["rows"]))

# ---- scoring (rules fixed 2026-11-13 18:05 SGT) ----
def score(pred):
    out = {}
    for comp, v in dft.items():
        if v["set"] != "test": continue
        pr = {r["D"]: r for r in pred["test_pairings"][comp]}; rows = []
        for r in v["rows"]:
            p = pr[r["D"]]; rows.append(dict(D=r["D"], Q=p["Q"], Q_dft=r["Q"], ratio=p["Q"] / r["Q"], dmu=p["dmu"], dmu_dft=r["dmu"]))
        dmu_dft = float(np.mean([r["dmu"] for r in v["rows"]]))
        direction = all(np.sign(x["Q"]) == np.sign(x["Q_dft"]) for x in rows)
        window = all(0.8 <= x["ratio"] <= 1.2 for x in rows if x["D"] >= 10)
        out[comp] = dict(dmu_dft=dmu_dft, eligible=abs(dmu_dft) >= 0.5, direction=direction, window=window, rows=rows)
    el = {c: r for c, r in out.items() if r["eligible"]}
    n_dir = sum(r["direction"] for r in el.values()); n_win = sum(r["window"] for r in el.values())
    hx4 = (n_dir == len(el)) and (n_win >= 0.8 * len(el))
    return dict(pairings=out, n_eligible=len(el), n_direction=n_dir, n_window=n_win, HX4=bool(hx4))
scores = {}
for f in sorted(glob.glob(os.path.join(FP, "*.x24_eval.json"))):
    n = os.path.basename(f).split(".")[0]; scores[n] = score(json.load(open(f)))
json.dump(scores, open(os.path.join(H, "x24_eval_scores.json"), "w"), indent=1, default=float)
print("\nmodel           eligible  right-direction  within+-20%(D10&15)  H-X4")
for n, s in scores.items():
    print(f"{n:16s} {s['n_eligible']:5d} {s['n_direction']:10d} {s['n_window']:14d}          {'PASS' if s['HX4'] else 'FAIL'}")
ef_ = [s for n, s in scores.items() if n.startswith("EF_")]
print(f"\nH-X5 (every E/F-only seed fails H-X4): {sum(not s['HX4'] for s in ef_)}/{len(ef_)} fail -> {'PASS' if all(not s['HX4'] for s in ef_) else 'FAIL'}")
print("\nper pairing, Q/Q_DFT at D = 6/10/15 (W seeds; E/F seeds)")
for comp in scores["W_s2026101902"]["pairings"]:
    r0 = scores["W_s2026101902"]["pairings"][comp]
    line = f"{comp:13s} dmu_DFT {r0['dmu_dft']:+.2f}{'' if r0['eligible'] else ' (not eligible)'} |"
    for n, s in scores.items():
        line += " " + "/".join(f"{x['ratio']:.2f}" for x in s["pairings"][comp]["rows"])
    print(line)
