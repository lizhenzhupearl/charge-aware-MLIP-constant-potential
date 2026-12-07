"""Checks q1-q5 of mlip/X17_planarQ_protocol.md on an existing labelled state. Usage: python x17_planar_check.py state.pt"""
import json, math, os, sys
import numpy as np, torch
from x17_common import build, fit_batch, LAB_PATH
import x15_r1_m2 as M
import x15_patches as XP
import x17_planar as PL
args, device, model, train_set, valid_set = build(seed=2026101902, order=2, r_max=float(os.environ.get("X17_RMAX", 7.5)))
model.load_state_dict(torch.load(sys.argv[1], map_location=device)); model.eval()
fit, fitb = fit_batch(train_set, device); ref = fitb.to_dict()
role = ref["m2_role"].view(-1).round().long(); grp = ref["m2_group"].view(-1).round().long(); gl, _ = XP._layer_index(ref)
S = PL.setup(ref, role, grp, gl, M.ROLE); rows = sorted(S)
lab = json.load(open(LAB_PATH))["stacks"]
out = model(ref, training=False, compute_force=False); x = out["density_coefficients"]
Qp = PL.planar_Q(S, x, rows); Qs = XP.layer_charges(ref, x)[torch.tensor(rows, device=device)][:, 0]; Qref = ref["layer_charge_ref"].view(-1, 2)[torch.tensor(rows, device=device)][:, 0]
xn = x.detach().cpu().numpy(); pos = ref["positions"].detach().cpu().numpy(); mx1 = mx4 = 0.0; ok2 = True; ok5 = True
print("stack | Q_DFT | monopole sum | planar analytic | planar grid | |an - grid| | g_up g_dn (label g) | same order")
for s, qp, qs, qr in zip(rows, Qp.tolist(), Qs.tolist(), Qref.tolist()):
    d = S[s]; i_s, i_p = d["i_s"].cpu().numpy(), d["i_p"].cpu().numpy(); c = d["c"]; nz = int(os.environ.get("NZ", 40000))
    z = np.arange(nz) * c / nz; n = np.zeros(nz); dq = xn[i_s, 0] - xn[i_p, 0]; dd = xn[i_s, 2] - xn[i_p, 2]
    for zi, qi, di in zip(pos[i_s, 2] % c, dq, dd):
        for k in (-1, 0, 1):
            u = z - zi - k * c; g = np.exp(-0.5 * (u / 1.5) ** 2) / (math.sqrt(2 * math.pi) * 1.5); n += qi * g + di * (u / 1.5 ** 2) * g
    r = (z - d["zc"] + c / 2) % c - c / 2; grid = float(n[(r >= d["lo"]) & (r < d["hi"])].sum() * c / nz)
    name = M.GROUP_NAME(int(grp[s])); gl_ = lab[name]["g"]
    mx1 = max(mx1, abs(qp - grid)); mx4 = max(mx4, abs(d["g_up"] - gl_), abs(d["g_dn"] - gl_)); ok2 &= d["same_order"]
    if name.endswith("D+15.00"): ok5 &= abs(qp / qs - 1) < 0.02
    print(f"{name} | {qr:.4f} | {qs:.4f} | {qp:.6f} | {grid:.6f} | {abs(qp - grid):.1e} | {d['g_up']:.6f} {d['g_dn']:.6f} ({gl_:.6f}) | {d['same_order']}")
print(f"(q1) max |analytic - grid| = {mx1:.2e} e (grid step {c / nz:.1e} A; threshold 1e-6)")
print(f"(q2) partner atoms in the same order: {ok2} (matched by position either way, tol 1e-4 A)")
print(f"(q4) max |midplane gap - label g| = {mx4:.2e} A")
print(f"(q5) D15 planar / monopole within 2 %: {ok5}")
# (q3) gradient of L_Q against central finite differences
def LQ():
    o = model(ref, training=False, compute_force=False)
    return (2.0 * (PL.planar_Q(S, o["density_coefficients"], rows) - Qref) ** 2 / Qref ** 2).mean()
for p in model.parameters(): p.requires_grad_(True)
L = LQ(); ps = [("chi readout 0", next(model.m.enegs_readouts[0].parameters())), ("e readout 1", next(model.e_readouts[1].parameters())),
               ("alpha readout 0", next(model.a_readouts[0].parameters())), ("hardness readout 0", next(model.m.hardness_readouts[0].parameters())),
               ("interaction 0", [p for p in model.m.interactions[0].parameters()][0])]
gr = torch.autograd.grad(L, [p for _, p in ps], allow_unused=True); worst = 0.0
for (nm, p), g in zip(ps, gr):
    if g is None: print(f"(q3) {nm}: no gradient path"); continue
    k = int(g.abs().reshape(-1).argmax()); h = 1e-5
    def bump(v):
        with torch.no_grad(): p.view(-1)[k] += v
    bump(h); Lp = float(LQ().detach()); bump(-2 * h); Lm = float(LQ().detach()); bump(h)
    fd = (Lp - Lm) / (2 * h); an = float(g.reshape(-1)[k]); rel_ = abs(fd - an) / max(abs(an), 1e-30); worst = max(worst, rel_)
    print(f"(q3) {nm}: autograd {an:+.6e}  FD {fd:+.6e}  rel {rel_:.1e}")
print(f"(q3) worst relative deviation {worst:.1e} (threshold 1e-5);  L_Q of this state = {float(L):.4e}")
