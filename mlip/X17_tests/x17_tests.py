"""X17 unit tests (protocol §4), before any training. Model at random init with NON-trivial site parameters
(readouts perturbed so chi, eta, e, alpha vary between atoms). Tests:
 T1 reduction: dipoles off -> charges equal MACEQEq's own QEq solver (AutogradHardness) for the same chi, eta.
 T2 stationarity: dE/dq_i = mu (common per graph) and dE/dp_i = 0 at the solution; total charge = Q0.
 T3 forces: autograd forces vs central finite differences (isolated layer and a stack).
 T4 equivariance: rotate a stack by 90 deg about z -> q invariant, p_z invariant, (p_x, p_y) rotated; E invariant.
 T5 cost: forward + backward time and peak memory for the 24-graph fit batch."""
import sys, time, json
import numpy as np
import torch
from x17_common import build, fit_batch
from mace.tools import torch_geometric

args, device, model, train_set, _ = build()
torch.manual_seed(7)
with torch.no_grad():                                             # non-trivial site parameters for the tests
    for blk in list(model.e_readouts) + list(model.a_readouts) + list(model.m.hardness_readouts) + list(model.m.enegs_readouts):
        for p in blk.parameters():
            p.add_(0.05 * torch.randn_like(p))
model.eval()
fit, batch = fit_batch(train_set, device)
res = {}


def single(d):
    return next(iter(torch_geometric.dataloader.DataLoader(dataset=[d], batch_size=1, shuffle=False))).to(device).to_dict()


# ---------------- T1  (reference: MACEQEq's own solver, but with an l=0 Coulomb module; MACEQEq feeds [N,1] charges to the
# l=1 module of the R1 argv, which mis-evaluates E_Coul (x17_debug_t1.py: 0.422 vs 0.339 eV; the l=0 reference agrees with [N,4]))
from graph_longrange.energy import GTOElectrostaticEnergy
from mace_scf.electrostatics.qeq import QEqClass
c0 = GTOElectrostaticEnergy(density_max_l=0, density_smearing_width=1.5, kspace_cutoff=float(model.m.kspace_cutoff),
                            include_self_interaction=True, pbc_handling=args.electrostatic_pbc_method).to(device)
QREF = QEqClass(qeq_coulomb_energy=c0, kspace_cutoff=model.m.kspace_cutoff, atomic_multipoles_smearing_width=1.5)
iso = [d for d in fit if int(round(float(d.m2_role))) == 2][0]
stk = [d for d in fit if int(round(float(d.m2_role))) == 1][0]
for name, d in (("iso", iso), ("stack", stk)):
    bd = single(d)
    model.dipoles = False
    out = model(bd, compute_force=False)
    q_x17 = out["density_coefficients"][:, 0].detach()
    chi, eta = out["chi"].detach(), out["eta"].detach()
    bd2 = dict(bd); bd2["positions"] = bd["positions"].detach().clone()
    q_ref = QREF(chi, eta, bd2).detach()
    res[f"T1_{name}_maxdiff"] = float((q_x17 - q_ref).abs().max())
    model.dipoles = True
print("T1 reduction to MACEQEq (dipoles off):", {k: f"{v:.2e}" for k, v in res.items() if k.startswith("T1")}, flush=True)

# ---------------- T2
for name, d in (("iso", iso), ("stack", stk)):
    bd = single(d)
    out = model(bd, compute_force=False)
    x = out["density_coefficients"].detach().clone().requires_grad_(True)
    pos = bd["positions"].detach()
    cell, pbc = bd["cell"][0:3], bd["pbc"][0:3]
    q, p = x[:, 0], x[:, 1:]
    chi, eta, ev, al = out["chi"].detach(), out["eta"].detach(), out["e_drive"].detach(), out["alpha"].detach()
    E = (chi * q + 0.5 * eta * q * q - (ev * p).sum(-1) + 0.5 * (p * p).sum(-1) / al).sum() + model.coulomb_graph(x, pos, cell, pbc).sum()
    g = torch.autograd.grad(E, x)[0]
    mu = float(out["fermi_level"][0])
    res[f"T2_{name}_dEdq_minus_mu"] = float((g[:, 0] - mu).abs().max())
    res[f"T2_{name}_dEdp"] = float(g[:, 1:].abs().max())
    res[f"T2_{name}_totalQ"] = float(x[:, 0].sum())
    res[f"T2_{name}_|p|max"] = float(p.abs().max())
print("T2 stationarity:", {k: f"{v:.2e}" for k, v in res.items() if k.startswith("T2")}, flush=True)

# ---------------- T3
for name, d in (("iso", iso), ("stack", stk)):
    bd = single(d)
    out = model(bd, compute_force=True)
    F = out["forces"].detach().cpu().numpy()
    h = 1e-4; errs = []
    for (a, c) in ((0, 2), (1, 0), (len(F) - 1, 1), (len(F) // 2, 2)):
        vals = []
        for s in (+1, -1):
            b2 = single(d); b2["positions"] = b2["positions"].detach().clone(); b2["positions"][a, c] += s * h
            vals.append(float(model(b2, compute_force=False)["energy"].detach()))
        fd = -(vals[0] - vals[1]) / (2 * h)
        errs.append(abs(fd - F[a, c]) / max(1e-3, abs(F[a, c])))
        res[f"T3_{name}_atom{a}_c{c}"] = (float(F[a, c]), fd)
    res[f"T3_{name}_maxrel"] = max(errs)
print("T3 forces vs FD:", {k: v for k, v in res.items() if k.startswith("T3")}, flush=True)

# ---------------- T4
bd = single(stk)
out = model(bd, compute_force=False)
Rz = torch.tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]], dtype=bd["positions"].dtype, device=device)
b2 = single(stk)
b2["positions"] = (bd["positions"].detach() @ Rz.T)
b2["cell"] = bd["cell"] @ Rz.T
b2["shifts"] = bd["shifts"] @ Rz.T
out2 = model(b2, compute_force=False)
x1, x2 = out["density_coefficients"].detach(), out2["density_coefficients"].detach()
res["T4_dE"] = float((out["energy"] - out2["energy"]).abs())
res["T4_dq"] = float((x1[:, 0] - x2[:, 0]).abs().max())
res["T4_dpz(e3nn idx2)"] = float((x1[:, 2] - x2[:, 2]).abs().max())
res["T4_|p_inplane| diff"] = float((x1[:, [1, 3]].norm(dim=1) - x2[:, [1, 3]].norm(dim=1)).abs().max())
print("T4 equivariance (90 deg about z):", {k: f"{v:.2e}" for k, v in res.items() if k.startswith("T4")}, flush=True)

# ---------------- T5
model.train()
torch.cuda.reset_peak_memory_stats() if device.type == "cuda" else None
t0 = time.time()
out = model(batch.to_dict(), training=True, compute_force=True)
loss = out["energy"].sum() + out["forces"].pow(2).sum() + out["density_coefficients"].pow(2).sum()
loss.backward()
res["T5_fwd_bwd_s"] = time.time() - t0
res["T5_peak_GB"] = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else None
print("T5 cost (24 graphs, E+F+multipoles, fwd+bwd):", res["T5_fwd_bwd_s"], "s, peak", res["T5_peak_GB"], "GB", flush=True)
json.dump(res, open("x17_tests.json", "w"), indent=1, default=str)
