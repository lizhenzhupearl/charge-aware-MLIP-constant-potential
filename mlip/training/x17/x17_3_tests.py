"""X17-3 unit tests (EXPERIMENTS 'X17-3 Step 1 PRE-REGISTRATION').
 T1  cubic terms zero -> identical to X17 (x, mu, E, F, d(M2 loss)/dtheta), same seed / same backbone weights.
 T2  stationarity with non-zero cubic terms; Newton iterations; convexity margin.
 T3  forces vs central FD: (a) trained X17-2 (fit1500_state.pt), (b) perturbed X17-3.
 T4  equivariance (90 deg about z), X17-3 perturbed.
 T6  implicit gradient of a charge loss vs FD in one cubic-readout parameter and one chi-readout parameter.
 J   min eigenvalue of the Coulomb Hessian J (PSD claim)."""
import json, sys
import torch
from x17_common import build, fit_batch, m2_loss
from mace.tools import torch_geometric

res = {}
args, device, m2, train_set, _ = build(order=2)
_, _, m3, _, _ = build(order=3)
m3.load_state_dict(m2.state_dict(), strict=False)            # same backbone + X17 readouts; cubic readouts stay zero
torch.manual_seed(7)
with torch.no_grad():
    for blk in list(m2.e_readouts) + list(m2.a_readouts) + list(m2.m.hardness_readouts) + list(m2.m.enegs_readouts):
        for p in blk.parameters():
            p.add_(0.05 * torch.randn_like(p))
m3.load_state_dict(m2.state_dict(), strict=False)
fit, batch = fit_batch(train_set, device)
single = lambda d: next(iter(torch_geometric.dataloader.DataLoader(dataset=[d], batch_size=1, shuffle=False))).to(device).to_dict()
iso = [d for d in fit if int(round(float(d.m2_role))) == 2][0]
stk = [d for d in fit if int(round(float(d.m2_role))) == 1][0]
sub = next(iter(torch_geometric.dataloader.DataLoader(dataset=[fit[i] for i in (0, 1, 2)], batch_size=3, shuffle=False))).to(device)

# ---------------- T1
o2 = m2(sub.to_dict(), training=True, compute_force=True); L2 = m2_loss(sub, o2) + o2["energy"].sum() * 1e-3 + o2["forces"].pow(2).sum()
g2 = torch.autograd.grad(L2, [p for p in m2.parameters()], allow_unused=True)
o3_ = m3(sub.to_dict(), training=True, compute_force=True); L3 = m2_loss(sub, o3_) + o3_["energy"].sum() * 1e-3 + o3_["forces"].pow(2).sum()
n2 = dict(m2.named_parameters()); n3 = dict(m3.named_parameters())
g3 = dict(zip(n3.keys(), torch.autograd.grad(L3, list(n3.values()), allow_unused=True)))
gd = max(float((a - g3[k]).abs().max() / (a.abs().max() + 1e-30)) for k, a in zip(n2.keys(), g2) if a is not None)
res.update(T1_dx=float((o2["density_coefficients"] - o3_["density_coefficients"]).abs().max()),
           T1_dmu=float((o2["fermi_level"] - o3_["fermi_level"]).abs().max()),
           T1_dE=float((o2["energy"] - o3_["energy"]).abs().max()), T1_dF=float((o2["forces"] - o3_["forces"]).abs().max()),
           T1_dloss=float(abs(L2 - L3)), T1_grad_maxrel=gd)
print("T1", res, flush=True)

# ---------------- J PSD
bd = single(stk)
J = m3.coulomb_J(bd["positions"], bd["cell"][0:3], bd["pbc"][0:3])
ev = torch.linalg.eigvalsh(J)
res["J_eig_min"], res["J_eig_max"] = float(ev[0]), float(ev[-1])

# ---------------- perturb the cubic readouts
torch.manual_seed(11)
with torch.no_grad():
    for blk in list(m3.g_readouts) + list(m3.k_readouts) + list(m3.w_readouts):
        for p in blk.parameters():
            p.add_(0.3 * torch.randn_like(p))
m3.eval()

# ---------------- T2
for name, d in (("iso", iso), ("stack", stk)):
    bd = single(d)
    out = m3(bd, compute_force=False)
    x = out["density_coefficients"].detach().clone().requires_grad_(True)
    pos = bd["positions"].detach(); cell, pbc = bd["cell"][0:3], bd["pbc"][0:3]
    P = [out[k].detach() for k in ("chi", "eta", "e_drive", "alpha", "gamma", "kappa", "w_drive")]
    E = m3.site_energy(x, *P).sum() + m3.coulomb_graph(x, pos, cell, pbc).sum()
    g = torch.autograd.grad(E, x)[0]
    mu = float(out["fermi_level"][0])
    res[f"T2_{name}"] = dict(dEdq_minus_mu=float((g[:, 0] - mu).abs().max()), dEdp=float(g[:, 1:].abs().max()),
                             totQ=float(x[:, 0].sum()), newton=out["newton"][0], lam_min=float(out["lambda_min"].min()),
                             gamma_rms=float(P[4].pow(2).mean().sqrt()), kappa_rms=float(P[5].pow(2).mean().sqrt()),
                             w_rms=float(P[6].pow(2).mean().sqrt()),
                             dx_vs_order2=float((out["density_coefficients"] - m2(single(d), compute_force=False)["density_coefficients"]).abs().max()))
print("T2", {k: v for k, v in res.items() if k.startswith("T2")}, flush=True)


# ---------------- T3
def t3(model, d, tag):
    bd = single(d)
    F = model(bd, compute_force=True)["forces"].detach()
    h = 1e-4; errs = []
    big = torch.argsort(F.abs().reshape(-1), descending=True)[:4]
    for flat in big.tolist():
        a, c = divmod(flat, 3)
        vals = []
        for s in (+1, -1):
            b2 = single(d); b2["positions"] = b2["positions"].detach().clone(); b2["positions"][a, c] += s * h
            vals.append(float(model(b2, compute_force=False)["energy"].detach()))
        fd = -(vals[0] - vals[1]) / (2 * h)
        errs.append(abs(fd - float(F[a, c])) / max(1e-6, abs(float(F[a, c]))))
        res[f"T3_{tag}_a{a}c{c}"] = (float(F[a, c]), fd)
    res[f"T3_{tag}_maxrel"] = max(errs)


t3(m3, iso, "x17_3_iso"); t3(m3, stk, "x17_3_stack")
mt, _ = build(order=2)[2], None
mt.load_state_dict(torch.load("fit1500_state.pt", map_location=device)); mt.eval()
t3(mt, iso, "x17_2trained_iso"); t3(mt, stk, "x17_2trained_stack")
print("T3", {k: v for k, v in res.items() if k.startswith("T3")}, flush=True)

# ---------------- T4
bd = single(stk); out = m3(bd, compute_force=False)
Rz = torch.tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]], dtype=bd["positions"].dtype, device=device)
b2 = single(stk); b2["positions"] = bd["positions"].detach() @ Rz.T; b2["cell"] = bd["cell"] @ Rz.T; b2["shifts"] = bd["shifts"] @ Rz.T
out2 = m3(b2, compute_force=False)
x1, x2 = out["density_coefficients"].detach(), out2["density_coefficients"].detach()
res.update(T4_dE=float((out["energy"] - out2["energy"]).abs()), T4_dq=float((x1[:, 0] - x2[:, 0]).abs().max()),
           T4_dpz=float((x1[:, 2] - x2[:, 2]).abs().max()),
           T4_dpinplane=float((x1[:, [1, 3]].norm(dim=1) - x2[:, [1, 3]].norm(dim=1)).abs().max()))
print("T4", {k: v for k, v in res.items() if k.startswith("T4")}, flush=True)

# ---------------- T6 implicit gradient vs FD
bd_s = single(stk)
def charge_loss(model):
    o = model(single(stk), compute_force=False)
    x = o["density_coefficients"]
    return (x[:, 0] ** 2).sum() + 3.0 * (x[:, 2] * torch.arange(x.shape[0], device=device)).sum()
for tag, prm in (("gamma_w", m3.g_readouts[0].linear.weight), ("w_w", m3.w_readouts[-1].linear.weight),
                 ("chi_w", m3.m.enegs_readouts[0].linear.weight)):
    m3.zero_grad(set_to_none=True)
    for p in m3.parameters():
        p.requires_grad_(True)
    L = charge_loss(m3); g = torch.autograd.grad(L, prm)[0].reshape(-1)
    j = int(torch.argmax(g.abs())); h = 1e-5
    with torch.no_grad():
        prm.view(-1)[j] += h; Lp = float(charge_loss(m3)); prm.view(-1)[j] -= 2 * h; Lm = float(charge_loss(m3)); prm.view(-1)[j] += h
    fd = (Lp - Lm) / (2 * h)
    res[f"T6_{tag}"] = (float(g[j]), fd, abs(fd - float(g[j])) / max(1e-12, abs(fd)))
print("T6", {k: v for k, v in res.items() if k.startswith("T6")}, flush=True)
json.dump(res, open("x17_3_tests.json", "w"), indent=1, default=str)
