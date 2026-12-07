"""X17-3 Step 1 representability fit (EXPERIMENTS 'X17-3 Step 1 PRE-REGISTRATION').
M2-only loss (1300 layer charge + 210 pair moment) on the 24 labelled graphs, full batch, Adam amsgrad lr 0.01, clip 10,
NSTEPS steps; order 3 adds the convexity barrier 100 * sum relu(0.02 - lambda_min)^2. Then evaluation at D 6-30.
Usage: python x17_rep.py ORDER(2|3) SEED NSTEPS out.json"""
import json, sys, time
import torch
from x17_common import build, fit_batch, m2_loss
from x17_eval import evaluate

ORDER, SEED, NSTEPS, OUT = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
args, device, model, train_set, _ = build(seed=SEED, order=ORDER)
fit, batch = fit_batch(train_set, device)
opt = torch.optim.Adam(model.parameters(), lr=0.01, amsgrad=True)
hist = []; t0 = time.time()
for step in range(NSTEPS + 1):
    model.train()
    out = model(batch.to_dict(), training=True, compute_force=False)
    lm = m2_loss(batch, out)
    bar = 100.0 * torch.relu(0.02 - out["lambda_min"]).pow(2).sum() if ORDER == 3 else torch.zeros((), device=device)
    L = lm + bar
    if step % 50 == 0 or step == NSTEPS:
        h = dict(step=step, loss=float(L), m2=float(lm), barrier=float(bar), t=time.time() - t0)
        if ORDER == 3:
            h.update(lam_min=float(out["lambda_min"].min()), newton_max_it=max(n["iters"] for n in out["newton"]),
                     newton_max_res=max(n["resid"] for n in out["newton"]),
                     gamma_rms=float(out["gamma"].pow(2).mean().sqrt()), kappa_rms=float(out["kappa"].pow(2).mean().sqrt()),
                     w_rms=float(out["w_drive"].pow(2).mean().sqrt()))
        hist.append(h); print(h, flush=True)
    if step == NSTEPS:
        break
    opt.zero_grad(set_to_none=True)
    L.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
    opt.step()
torch.save(model.state_dict(), OUT.replace(".json", "_state.pt"))
res = evaluate(model, device)
json.dump(dict(order=ORDER, seed=SEED, hist=hist, eval=res), open(OUT, "w"), indent=1)
