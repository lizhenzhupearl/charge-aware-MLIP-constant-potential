"""Checks c1-c3 of mlip/X19_pair_per_gap_protocol.md on an existing labelled state. Usage: python x19_check.py pn|c2 state.pt"""
import json, math, os, sys
import numpy as np, torch
from ase import Atoms
from x17_common import build, fit_batch
import x15_r1_m2 as M
import x15_patches as XP
import x17_planar as PL
import x17_eval as EV
SYS = sys.argv[1]
args, device, model, train_set, valid_set = build(seed=2026101902, order=2, r_max=float(os.environ.get("X17_RMAX", 7.5)))
model.load_state_dict(torch.load(sys.argv[2], map_location=device)); model.eval()
fit, fitb = fit_batch(train_set, device); ref = fitb.to_dict()
role = ref["m2_role"].view(-1).round().long(); grp = ref["m2_group"].view(-1).round().long(); gl, _ = XP._layer_index(ref)
S = PL.setup(ref, role, grp, gl, M.ROLE); PL.setup_dphi(ref, S, gl); rows = sorted(S)
out = model(ref, training=False, compute_force=False); x = out["density_coefficients"]
dp = PL.dphi(S, x, rows).tolist(); Qp = PL.planar_Q(S, x, rows).tolist()
xn = x.detach().cpu().numpy(); pos = ref["positions"].detach().cpu().numpy()
if SYS == "c2":
    AN = {st["D"]: st for st in json.load(open(os.path.join(os.environ["X17C2_DIR"], "C2_dft_analysis.json")))["stacks"]}
mx = 0.0
print("stack | dphi linear weights | dphi evaluator grid | diff | dphi_DFT | (dphi_DFT - dmu_iso)/dmu_iso | model delta (planar Q) / DFT delta")
for s, d1, qp in zip(rows, dp, Qp):
    d = S[s]; i_s, i_p = d["i_s"].cpu().numpy(), d["i_p"].cpu().numpy(); name = M.GROUP_NAME(int(grp[s])); D = int(round(float(name.split("D")[-1])))
    cell = ref["cell"][3 * s: 3 * s + 3].detach().cpu().numpy(); c = cell[2, 2]
    at = Atoms("H" * len(i_s), positions=pos[i_s], cell=cell, pbc=True)
    dq = xn[i_s, 0] - xn[i_p, 0]; dd = xn[i_s, 2] - xn[i_p, 2]; lay = (gl[d["i_s"]] - 2 * s).cpu().numpy()
    z, phi = EV.planar_phi(at, dq, dd); zz = pos[i_s, 2] % c
    zc, za = EV.cm(zz[lay == 0], c), EV.cm(zz[lay == 1], c)
    d2 = float(np.interp(zc, z, phi) - np.interp(za, z, phi)); mx = max(mx, abs(d1 - d2))
    if SYS == "pn":
        comp = name.split("/")[1]; Qd, dd_, dmu = EV.QIND[comp][D], EV.DIND[comp][D], EV.DMU[comp]
    else:
        Qd, dd_, dmu = AN[D]["Q"], AN[D]["delta"], 1.571
    ref_ = Qd * (d["g_up"] - dd_) / (2 * EV.EPS0 * d["area"])
    print(f"{name} | {d1:.6f} | {d2:.6f} | {abs(d1 - d2):.1e} | {ref_:.4f} | {100 * (ref_ / dmu - 1):+.1f} % | {d['g_up'] - 2 * EV.EPS0 * d['area'] * d1 / qp:.2f} / {dd_:.2f}")
print(f"(c1) max |linear - evaluator| = {mx:.2e} V (threshold 1e-6)")
Dref = torch.tensor([ (EV.QIND[M.GROUP_NAME(int(grp[s])).split('/')[1]][int(round(float(M.GROUP_NAME(int(grp[s])).split('D')[-1])))] if SYS == 'pn' else AN[int(round(float(M.GROUP_NAME(int(grp[s])).split('D')[-1])))]['Q']) for s in rows], device=device)
def LP():
    o = model(ref, training=False, compute_force=False)
    return ((PL.dphi(S, o["density_coefficients"], rows) - 1.5) ** 2).mean()
for p in model.parameters(): p.requires_grad_(True)
L = LP(); ps = [("chi readout 0", next(model.m.enegs_readouts[0].parameters())), ("e readout 1", next(model.e_readouts[1].parameters())),
               ("alpha readout 0", next(model.a_readouts[0].parameters())), ("hardness readout 0", next(model.m.hardness_readouts[0].parameters()))]
gr = torch.autograd.grad(L, [p for _, p in ps]); worst = 0.0
for (nm, p), g in zip(ps, gr):
    idx = tuple(int(v) for v in torch.nonzero(g.abs() == g.abs().max())[0]); h = 1e-5
    with torch.no_grad(): p[idx] += h
    Lp = float(LP().detach())
    with torch.no_grad(): p[idx] -= 2 * h
    Lm = float(LP().detach())
    with torch.no_grad(): p[idx] += h
    fd = (Lp - Lm) / (2 * h); rel = abs(fd - float(g[idx])) / max(abs(fd), 1e-30); worst = max(worst, rel)
    print(f"   {nm}: autograd {float(g[idx]):+.6e}  FD {fd:+.6e}  rel {rel:.1e}")
print(f"(c2) worst relative gradient deviation {worst:.1e} (threshold 1e-5)")
