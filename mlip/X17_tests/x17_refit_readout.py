"""Step 3 diagnostic 2: refit ONLY the energy readouts (model.m.readouts) of a trained X17 state on E/F (EXPERIMENTS
'Step 3 diagnostic 2 ... PRE-REGISTRATION'). Charges are unchanged by construction (checked bitwise).
Usage: python x17_refit_readout.py state.pt outdir [epochs]"""
import copy, json, math, os, sys
import numpy as np, torch
from x17_common import build, fit_batch
from mace.tools import torch_geometric
from mace_scf.electrostatics.loss import _LOSS_FUNCTIONS
from mace_scf.utils.load_data import load_train_valid_sets_from_xyz
import x17_eval as EV
ST, OUT = sys.argv[1], sys.argv[2]; EP = int(sys.argv[3]) if len(sys.argv) > 3 else 100
os.makedirs(OUT, exist_ok=True)
args, device, model, train_set, valid_set = build(order=2)
model.load_state_dict(torch.load(ST, map_location=device))
a2 = copy.deepcopy(args); a2.valid_file = args.test_file
_, test_set, _, _, _ = load_train_valid_sets_from_xyz(a2, a2.config_type_weights)
ro = [p for p in model.m.readouts.parameters()]
ro_ids = {id(p) for p in ro}
frozen0 = {n: p.detach().clone() for n, p in model.named_parameters() if id(p) not in ro_ids}
fit, fitb = fit_batch(train_set, device)
x_before = model(fitb.to_dict(), compute_force=False)["density_coefficients"].detach().clone()
print("readout params:", sum(p.numel() for p in ro), " frozen params:", sum(v.numel() for v in frozen0.values()), flush=True)
opt = torch.optim.Adam(ro, lr=1e-3, amsgrad=True)
gen = torch.Generator(); gen.manual_seed(1)
loader = torch_geometric.dataloader.DataLoader(dataset=train_set, batch_size=4, shuffle=True, drop_last=True, generator=gen)
nsteps = EP * len(loader); sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (1e-5 + 0.5 * (1e-3 - 1e-5) * (1 + math.cos(math.pi * min(s, nsteps) / nsteps))) / 1e-3)
ema = {id(p): p.detach().clone() for p in ro}


def evalset(ds):
    se = ae = sf = af = ng = nf = 0.0
    for b in torch_geometric.dataloader.DataLoader(dataset=ds, batch_size=8, shuffle=False):
        b = b.to(device); o = model(b.to_dict(), compute_force=True); nat = (b.ptr[1:] - b.ptr[:-1]).to(o["energy"].dtype)
        de = (o["energy"].detach() - b.energy.view(-1)) / nat; df = o["forces"].detach() - b.forces
        ae += float(de.abs().sum()); ng += len(nat); af += float(df.abs().sum()); nf += df.numel()
    return dict(E_mae_meV=1000 * ae / ng, F_mae_meV=1000 * af / nf)


def swap_ema():
    with torch.no_grad():
        for p in ro:
            t = p.detach().clone(); p.copy_(ema[id(p)]); ema[id(p)] = t


print("before:", "test", evalset(test_set), flush=True)
hist = []
for ep in range(EP):
    model.train()
    for b in loader:
        b = b.to(device); o = model(b.to_dict(), training=True, compute_force=True)
        L = 1000.0 * _LOSS_FUNCTIONS["energy_per_atom"](b, o) + 100.0 * _LOSS_FUNCTIONS["forces"](b, o)
        opt.zero_grad(set_to_none=True); L.backward(); torch.nn.utils.clip_grad_norm_(ro, 10.0); opt.step(); sched.step()
        with torch.no_grad():
            for p in ro: ema[id(p)].mul_(0.99).add_(p.detach(), alpha=0.01)
        for p in model.parameters(): p.grad = None
    if ep % 10 == 0 or ep == EP - 1:
        swap_ema(); model.eval(); v = evalset(valid_set); swap_ema()
        hist.append(dict(epoch=ep, **v)); print(hist[-1], flush=True)
swap_ema(); model.eval()                                   # final: EMA readouts
same = all(torch.equal(p.detach(), frozen0[n]) for n, p in model.named_parameters() if id(p) not in ro_ids)
x_after = model(fitb.to_dict(), compute_force=False)["density_coefficients"].detach()
print("non-readout params bitwise identical:", same, " max |dx| on label batch:", float((x_after - x_before).abs().max()), flush=True)
test = evalset(test_set); print("after: test", test, flush=True)
torch.save(model.state_dict(), os.path.join(OUT, "refit_state.pt"))
res = EV.evaluate(model, device)
json.dump(dict(state=ST, hist=hist, test=test, frozen_identical=same, max_dx=float((x_after - x_before).abs().max()), eval=res), open(os.path.join(OUT, "result.json"), "w"), indent=1)
