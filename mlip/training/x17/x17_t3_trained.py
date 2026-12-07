"""T3 on trained models: autograd forces vs central finite differences (largest 4 force components) on a labelled stack,
an isolated layer and a bulk config. Usage: X17_RMAX=7.5 python x17_t3_trained.py state.pt"""
import sys, torch
from x17_common import build, fit_batch
from mace.tools import torch_geometric
args, device, model, train_set, _ = build(order=2)
model.load_state_dict(torch.load(sys.argv[1], map_location=device)); model.eval()
one = lambda d: next(iter(torch_geometric.dataloader.DataLoader(dataset=[d], batch_size=1, shuffle=False))).to(device).to_dict()
picks = {"stack": [d for d in train_set if int(round(float(d.m2_role))) == 1][0],
         "iso": [d for d in train_set if int(round(float(d.m2_role))) == 2][0], "bulk": train_set[0]}
for name, d in picks.items():
    F = model(one(d), compute_force=True)["forces"].detach(); errs = []
    for flat in torch.argsort(F.abs().reshape(-1), descending=True)[:4].tolist():
        a, c = divmod(flat, 3); v = []
        for s in (1, -1):
            b = one(d); b["positions"] = b["positions"].detach().clone(); b["positions"][a, c] += s * 1e-4
            v.append(float(model(b, compute_force=False)["energy"].detach()))
        fd = -(v[0] - v[1]) / 2e-4; errs.append(abs(fd - float(F[a, c])) / abs(float(F[a, c])))
    print(f"T3 {name}: max|F| {float(F.abs().max()):.3f} eV/A, max rel err vs FD {max(errs):.2e}", flush=True)
