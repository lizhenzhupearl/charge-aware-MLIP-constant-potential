"""X21 analysis: DFT layer charges (planar integral of rho_stack - sum rho_layers between gap midplanes), levels of the isolated
layers W = E_F - V_vac, compared with the model predictions recorded before the DFT (mlip/X17_tests/x21/predict.json)."""
import json, os, numpy as np
from ase.io import read
meta = json.load(open("x21_meta.json")); pred = json.load(open("../../mlip/X17_tests/x21/predict.json")); R = "results"
def load(fn):
    l = open(fn).read().split("\n"); c = float(l[0].split("c=")[1].split()[0]); return c, np.array([float(x) for x in l[1:] if x.strip()])
def integ(z, y, lo, hi, c, n=20000):                      # periodic integral of y(z) from lo to hi (hi - lo < c)
    t = lo + (np.arange(n) + 0.5) * (hi - lo) / n; return float(np.interp(t % c, np.r_[z, c], np.r_[y, y[0]]).sum() * (hi - lo) / n)
fam = lambda s: "levels-only" if "x20/W-pn" in s else ("labelled" if "/full_" in s else "E/F-only")
out = {}
for case, m in sorted(meta.items()):
    tags = ["stack"] + [f"L{k}" for k in range(len(m["idx"]))]
    if not all(os.path.exists(f"{R}/{case}/{t}/DONE") for t in tags): print(case, "not finished"); continue
    st = read(f"{case}/stack/POSCAR"); c, rs = load(f"{R}/{case}/stack/rho.dat"); nz = len(rs); z = np.arange(nz) * c / nz; g = m["g"]
    dl = rs.copy(); W = []
    for k, ii in enumerate(m["idx"]):
        _, rk = load(f"{R}/{case}/L{k}/rho.dat"); dl -= rk
        _, V = load(f"{R}/{case}/L{k}/V.dat"); zz = st.positions[ii, 2]
        dist = np.min(np.abs((z[:, None] - zz[None, :] + c / 2) % c - c / 2), axis=1); far = dist >= dist.max() - 0.5
        ef = float(open(f"{R}/{case}/L{k}/efermi.txt").read().split(":")[1].split()[0]); W.append(ef - V[far].mean())
    dl /= c                                                # induced electron line density (e/A)
    Q = [-integ(z, dl, st.positions[ii, 2].min() - g / 2, st.positions[ii, 2].max() + g / 2, c) for ii in m["idx"]]
    out[case] = dict(Q=Q, W=W, residual=float(sum(Q)))
    print(f"\n{case}  layers {m['layers']}\n  DFT   Q {np.round(Q, 4)} (sum {sum(Q):+.1e})   W {np.round(W, 3)}")
    for S, v in pred.items():
        p = v[case]; print(f"  {fam(S):11s} {S.split('/')[-2][-16:]:>16s} Q {np.round(p['Q_planar'], 4)}  ratio {np.round(np.array(p['Q_planar']) / np.array(Q), 2)}  W-W_DFT(meV) {np.round(1000 * (np.array(p['W']) - np.array(W))).astype(int) if fam(S) != 'E/F-only' else ''}")
json.dump(out, open("results/x21_dft.json", "w"), indent=1)
