"""X17-3 Step 1b representability diagnostic (EXPERIMENTS 'X17-3 Step 1b ... PRE-REGISTRATION').
Relative M2 loss (each labelled D by relative error), cosine lr 0.01 -> 1e-4 over NSTEPS, EMA (0.995) evaluated,
convexity barrier for order 3. Usage: python x17_rep2.py ORDER(2|3) SEED NSTEPS out.json"""
import copy, json, math, sys, time
import torch
from x17_common import build, fit_batch
from x17_eval import evaluate
import x15_patches as XP
import x15_r1_m2 as M

ORDER, SEED, NSTEPS, OUT = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
args, device, model, train_set, _ = build(seed=SEED, order=ORDER)
fit, batch = fit_batch(train_set, device)
ref = batch.to_dict()
opt = torch.optim.Adam(model.parameters(), lr=0.01, amsgrad=True)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (1e-4 + 0.5 * (0.01 - 1e-4) * (1 + math.cos(math.pi * min(s, NSTEPS) / NSTEPS))) / 0.01)
ema = {k: v.detach().clone() for k, v in model.state_dict().items()}
DEC = 0.995


def rel_m2(out):
    dens = out["density_coefficients"]
    rows, PA, PB, _ = M.induced_pairs(ref, dens)
    idx = torch.tensor(rows, device=dens.device)
    Pref = ref["m2_pair_ref"].view(-1)[idx]
    Q = XP.layer_charges(ref, dens)[idx]                                     # [n_stacks, 2]
    Qref = ref["layer_charge_ref"].view(-1, 2)[idx]
    lq = ((Q - Qref) ** 2 / Qref ** 2).sum(-1)
    lp = ((PA - Pref) ** 2 + (PB - Pref) ** 2) / Pref ** 2
    return (lq + lp).mean(), lq.detach(), lp.detach()


hist = []; t0 = time.time()
for step in range(NSTEPS + 1):
    model.train()
    out = model(batch.to_dict(), training=True, compute_force=False)
    lm, lq, lp = rel_m2(out)
    bar = 100.0 * torch.relu(0.02 - out["lambda_min"]).pow(2).sum() if ORDER == 3 else torch.zeros((), device=device)
    L = lm + bar
    if step % 100 == 0 or step == NSTEPS:
        h = dict(step=step, loss=float(L), rel_m2=float(lm), barrier=float(bar), lr=opt.param_groups[0]["lr"],
                 rel_q_per_stack=[round(float(v), 4) for v in lq], rel_p_per_stack=[round(float(v), 4) for v in lp], t=time.time() - t0)
        if ORDER == 3:
            h.update(lam_min=float(out["lambda_min"].min()), newton_max_it=max(n["iters"] for n in out["newton"]),
                     gamma_rms=float(out["gamma"].pow(2).mean().sqrt()), kappa_rms=float(out["kappa"].pow(2).mean().sqrt()),
                     w_rms=float(out["w_drive"].pow(2).mean().sqrt()))
        hist.append(h); print(h, flush=True)
    if step == NSTEPS:
        break
    opt.zero_grad(set_to_none=True)
    L.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
    opt.step(); sched.step()
    with torch.no_grad():
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                ema[k].mul_(DEC).add_(v.detach(), alpha=1 - DEC)
            else:
                ema[k].copy_(v)
torch.save(model.state_dict(), OUT.replace(".json", "_raw_state.pt"))
model.load_state_dict(ema)
torch.save(model.state_dict(), OUT.replace(".json", "_ema_state.pt"))
model.train()
oe = model(batch.to_dict(), training=False, compute_force=False)
lme, lqe, lpe = rel_m2(oe)
print("EMA rel_m2", float(lme), [round(float(v), 4) for v in lqe], [round(float(v), 4) for v in lpe], flush=True)
res = evaluate(model, device)
json.dump(dict(order=ORDER, seed=SEED, hist=hist, ema_rel_m2=float(lme), eval=res), open(OUT, "w"), indent=1)
