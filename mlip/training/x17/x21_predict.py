"""X21: model predictions for layer combinations never seen together (evaluation only; written BEFORE the DFT reference exists).
For each case: induced multipoles = stack - isolated layers (same geometry); planar-integrated charge of each layer between the gap
midplanes (DFT definition); level of each isolated layer W = phi_vac - mu; E_int.
Usage: X17_RMAX=7.5 python x21_predict.py x21_dir out.json state.pt [...]"""
import json, os, sys
import numpy as np, torch
from ase.io import read
from x17_common import build
import x17_eval as EV
XD, OUT, STATES = sys.argv[1], sys.argv[2], sys.argv[3:]
args, device, model, _, _ = build(seed=2026101902, order=2, r_max=float(os.environ.get("X17_RMAX", 7.5)))
meta = json.load(open(f"{XD}/x21_meta.json"))


def line(atoms, q, d, nz=8000):
    c = atoms.cell.lengths()[2]; z = np.arange(nz) * c / nz; n = np.zeros(nz)
    for zi, qi, di in zip(atoms.positions[:, 2], q, d):
        for k in (-1, 0, 1):
            u = z - zi - k * c; g = np.exp(-0.5 * (u / EV.SIG) ** 2) / (np.sqrt(2 * np.pi) * EV.SIG)
            n += qi * g + di * (u / EV.SIG ** 2) * g
    return z, n


ALL = {}
for S in STATES:
    model.load_state_dict(torch.load(S, map_location=device)); model.eval(); ALL[S] = {}
    for case, m in sorted(meta.items()):
        st = read(f"{XD}/{case}/stack/POSCAR"); c = m["c"]; g = m["g"]; rs = EV.run(model, device, st)
        dq, dd = rs["q"].copy(), rs["dz"].copy(); W, Esum = [], 0.0
        for ii in m["idx"]:
            sub = st[ii]; r = EV.run(model, device, sub); dq[ii] -= r["q"]; dd[ii] -= r["dz"]; Esum += r["E"]
            W.append(EV.phi_vac(sub, r["q"], r["dz"]) - r["mu"])
        z, n = line(st, dq, dd); dz = c / len(z); zz = st.positions[:, 2]; Qp, Qs = [], []
        for ii in m["idx"]:
            lo, hi = zz[ii].min() - g / 2, zz[ii].max() + g / 2; u = (z - lo) % c
            Qp.append(float(n[u < (hi - lo)].sum() * dz)); Qs.append(float(dq[ii].sum()))
        ALL[S][case] = dict(Q_planar=Qp, Q_sum=Qs, W=W, mu_stack=rs["mu"], Eint_meV=1000 * (rs["E"] - Esum), max_dd=float(np.abs(dd).max()))
        print(S.split("/")[-2], case, "Q_pl", np.round(Qp, 4), "sum", np.round(Qs, 4), "W", np.round(W, 3), f"Eint {1000 * (rs['E'] - Esum):.1f} meV", flush=True)
json.dump(ALL, open(OUT, "w"), indent=1)
