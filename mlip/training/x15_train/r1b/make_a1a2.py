"""Run in x15_train/r1b. Builds:
  fit_test_r1b3.py  = fit_test_r1b2.py + two env options (default = identical behaviour):
      X15_BATCH=triplet   -> each optimizer step uses ONE labelled triplet (stack + its 2 isolated layers); the 8 triplets
                             are visited in a random order per pass (torch.Generator(SEED + pass)); the read-out
                             (diag every 25 steps) still uses the full 24-graph batch.
      X15_LR_SCHED=<json> -> per-step learning rate list (length >= NSTEPS), applied to all param groups before each step.
  lr_r1_steps1500.json = R1 per-epoch LR (ReduceLROnPlateau replay from R1's logged valid losses, verified against the
                         R1 checkpoint LRs) mapped to 1500 steps: step s -> epoch floor(s * 331 / 1500).
"""
import json

src = open("fit_test_r1b2.py").read()
t = src
old = 'batch = next(iter(torch_geometric.dataloader.DataLoader(dataset=fit, batch_size=24, shuffle=False))).to(device)'
new = old + '''
BATCH_MODE = os.environ.get("X15_BATCH", "full")
LR_SCHED = json.load(open(os.environ["X15_LR_SCHED"])) if os.environ.get("X15_LR_SCHED") else None
if BATCH_MODE == "triplet":
    _role = [int(round(float(d.m2_role))) for d in fit]
    _grp = [int(round(float(d.m2_group))) for d in fit]
    TRIPLETS = []
    for _i, _r in enumerate(_role):
        if _r == 1:
            _c = [j for j in range(len(fit)) if _grp[j] == _grp[_i] and _role[j] == 2]
            _a = [j for j in range(len(fit)) if _grp[j] == _grp[_i] and _role[j] == 3]
            assert len(_c) == 1 and len(_a) == 1
            TRIPLETS.append(next(iter(torch_geometric.dataloader.DataLoader(
                dataset=[fit[_i], fit[_c[0]], fit[_a[0]]], batch_size=3, shuffle=False))).to(device))
    assert len(TRIPLETS) == 8
    _order = []


def train_batch(step):
    if BATCH_MODE != "triplet":
        return batch
    global _order
    if not _order:
        _g = torch.Generator(); _g.manual_seed(SEED + step // 8)
        _order = torch.randperm(8, generator=_g).tolist()
    return TRIPLETS[_order.pop(0)]'''
assert t.count(old) == 1
t = t.replace(old, new)

old = '    out = wrapper(model, batch.to_dict(), training=True)'
new = '''    if LR_SCHED is not None:
        for _pg in optimizer.param_groups:
            _pg["lr"] = LR_SCHED[step]
    tb = train_batch(step)
    out = wrapper(model, tb.to_dict(), training=True)'''
assert t.count(old) == 1
t = t.replace(old, new)

old = '    loss = m2(batch, out)'
new = '    loss = m2(tb, out)'
assert t.count(old) == 1
t = t.replace(old, new)

old = 'summary = dict(kind=KIND, seed=SEED,'
new = 'summary = dict(batch_mode=BATCH_MODE, lr_sched=os.environ.get("X15_LR_SCHED"), kind=KIND, seed=SEED,'
assert t.count(old) == 1
t = t.replace(old, new)
open("fit_test_r1b3.py", "w").write(t)

# ---- R1 LR replay: torch ReduceLROnPlateau(mode min, factor 0.8, patience 15, threshold 1e-4 rel), stepped at the
# start of every epoch > stage start with the previous epoch's valid loss; stage s1 (epoch 231) sets lr 0.001 and
# continues the same scheduler state (R1 checkpoints: s1 'best' carried over from s0).
V = [e["valid_loss"] for e in json.load(open("../r1/r1_scf_stats.json"))["epochs"]]
best, bad, lr = float("inf"), 0, 0.01
LR = []
for ep in range(331):
    if ep == 231:
        lr = 0.001
    if ep > 0 and ep != 231:
        m = V[ep - 1]
        if m < best * (1 - 1e-4):
            best, bad = m, 0
        else:
            bad += 1
        if bad > 15:
            lr *= 0.8
            bad = 0
    LR.append(lr)
CK = {128: 0.008, 208: 0.008, 227: 0.0064, 228: 0.0064, 231: 0.001, 245: 0.001, 249: 0.0008, 262: 0.00064,
      283: 0.000512, 300: 0.0004096, 310: 0.00032768, 328: 0.000262144, 110: 0.01}
bad_ck = {e: (LR[e], v) for e, v in CK.items() if abs(LR[e] - v) > 1e-12}
print("R1 LR replay vs checkpoints, mismatches:", bad_ck)
steps = [LR[min(330, s * 331 // 1500)] for s in range(1501)]
json.dump(steps, open("lr_r1_steps1500.json", "w"))
print("written fit_test_r1b3.py, lr_r1_steps1500.json; lr at steps 0/600/1000/1100/1499:",
      [steps[s] for s in (0, 600, 1000, 1100, 1499)])
