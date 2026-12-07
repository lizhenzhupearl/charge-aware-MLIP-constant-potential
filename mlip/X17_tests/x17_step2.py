"""Step 2: B1 labels + 1000 x energy_per_atom (EXPERIMENTS 'Step 2 ... PRE-REGISTRATION'). Based on B1: thermodynamic-pair labels (EXPERIMENTS 'B1 ... PRE-REGISTRATION').
Loss = relative layer charge (8 stacks) + relative Delta mu_s on the two D15 stacks, where
Delta mu_s = -(lambda_cat - lambda_an) from the layer-constrained solve at Q = 0 (slope of E(Q); Step A).
Recipe as x17_rep2.py. Usage: python x17_b1.py SEED NSTEPS out.json"""
import json, math, sys, time
import torch
from x17_common import build, fit_batch
from x17_eval import evaluate
from mace_scf.electrostatics.loss import _LOSS_FUNCTIONS
import x15_patches as XP
import x15_r1_m2 as M

SEED, NSTEPS, OUT = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
DMU = {"LaFeAsO": 1.589, "CaFeAsF": 1.255}
args, device, model, train_set, _ = build(seed=SEED, order=2)
fit, batch = fit_batch(train_set, device)
ref = batch.to_dict()
role = ref["m2_role"].view(-1).round().long(); grp = ref["m2_group"].view(-1).round().long()
D15 = {}
for gi in range(len(role)):
    if role[gi] == 1:
        nm = M.GROUP_NAME(int(grp[gi]))
        if nm.endswith("D+15.00"):
            D15[nm.split("/")[1]] = gi
assert set(D15) == set(DMU), D15
gl, L = XP._layer_index(ref)
JC = {}
for comp, gi in D15.items():                                  # Coulomb Hessian of the two D15 stacks (positions fixed)
    sl = slice(int(ref["ptr"][gi]), int(ref["ptr"][gi + 1]))
    pos = ref["positions"][sl].detach(); n = pos.shape[0]
    cell, pbc = ref["cell"][3 * gi: 3 * gi + 3], ref["pbc"][3 * gi: 3 * gi + 3]
    x0 = torch.zeros(n, 4, dtype=pos.dtype, device=device, requires_grad=True)
    g = torch.autograd.grad(model.coulomb_graph(x0, pos, cell, pbc), x0, create_graph=True)[0].reshape(-1)
    J = torch.vmap(lambda v: torch.autograd.grad(g, x0, v, retain_graph=True)[0].reshape(-1), chunk_size=32)(torch.eye(4 * n, dtype=pos.dtype, device=device)).detach()
    layer = (gl[sl] - 2 * gi)
    C = torch.zeros(2, 4 * n, dtype=pos.dtype, device=device)
    C[0, 4 * torch.where(layer == 0)[0]] = 1.0; C[1, 4 * torch.where(layer == 1)[0]] = 1.0
    JC[comp] = (sl, J, C, n)


def dmu_slope(out, comp):
    sl, J, C, n = JC[comp]
    chi, eta, ev, al = out["chi"][sl], out["eta"][sl], out["e_drive"][sl], out["alpha"][sl]
    H = torch.diag(torch.cat([eta.view(n, 1), (1.0 / al).view(n, 1).expand(n, 3)], 1).reshape(-1))
    b = torch.cat([chi.view(n, 1), -ev], 1).reshape(-1)
    m = 4 * n
    K = torch.zeros(m + 2, m + 2, dtype=J.dtype, device=device)
    K = K.index_put((torch.arange(m, device=device).view(-1, 1), torch.arange(m, device=device).view(1, -1)), J + H)
    K[:m, m:] = -C.T; K[m:, :m] = C
    sol = torch.linalg.solve(K, torch.cat([-b, torch.zeros(2, dtype=J.dtype, device=device)]))
    return -(sol[m] - sol[m + 1])


def losses(out):
    dens = out["density_coefficients"]
    rows = [s for s in range(len(role)) if role[s] == 1]
    idx = torch.tensor(rows, device=device)
    Q = XP.layer_charges(ref, dens)[idx]; Qref = ref["layer_charge_ref"].view(-1, 2)[idx]
    lq = ((Q - Qref) ** 2 / Qref ** 2).sum(-1)
    dm = {c: dmu_slope(out, c) for c in DMU}
    lmu = torch.stack([((dm[c] - DMU[c]) / DMU[c]) ** 2 for c in DMU])
    le = _LOSS_FUNCTIONS["energy_per_atom"](batch, out)
    nat = (ref["ptr"][1:] - ref["ptr"][:-1]).to(out["energy"].dtype)
    rmse = float(torch.sqrt((((out["energy"] - ref["energy"].view(-1)) / nat) ** 2).mean()).detach())
    return lq.mean() + lmu.mean() + 1000.0 * le, lq.detach(), dict({c: float(v) for c, v in dm.items()}, E_rmse_meV=1000 * rmse)


opt = torch.optim.Adam(model.parameters(), lr=0.01, amsgrad=True)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (1e-4 + 0.5 * (0.01 - 1e-4) * (1 + math.cos(math.pi * min(s, NSTEPS) / NSTEPS))) / 0.01)
ema = {k: v.detach().clone() for k, v in model.state_dict().items()}
hist = []; t0 = time.time()
for step in range(NSTEPS + 1):
    model.train()
    out = model(batch.to_dict(), training=True, compute_force=False)
    L, lq, dm = losses(out)
    if step % 100 == 0 or step == NSTEPS:
        h = dict(step=step, loss=float(L), rel_q=[round(float(v), 4) for v in lq], dmu_s=dm, lr=opt.param_groups[0]["lr"], t=time.time() - t0)
        hist.append(h); print(h, flush=True)
    if step == NSTEPS:
        break
    opt.zero_grad(set_to_none=True); L.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
    opt.step(); sched.step()
    with torch.no_grad():
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point: ema[k].mul_(0.995).add_(v.detach(), alpha=0.005)
            else: ema[k].copy_(v)
model.load_state_dict(ema); torch.save(model.state_dict(), OUT.replace(".json", "_ema_state.pt"))
oe = model(batch.to_dict(), training=False, compute_force=False)
Le, lqe, dme = losses(oe)
print("EMA loss", float(Le), [round(float(v), 4) for v in lqe], dme, flush=True)
res = evaluate(model, device)
json.dump(dict(seed=SEED, hist=hist, ema_loss=float(Le), ema_dmu_s=dme, eval=res), open(OUT, "w"), indent=1)
