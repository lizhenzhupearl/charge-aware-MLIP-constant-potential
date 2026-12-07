"""Step 3 diagnostic 3: teacher-student (EXPERIMENTS 'Step 3 diagnostic 3 ... PRE-REGISTRATION').
Composite E = E_loc^S(R) + E_ch^T(R), E_ch^T = site + Coulomb energy of the frozen teacher at its own q*.
Student = fresh X17 backbone, only its energy contributions are used (charge heads unused). Trained on residual targets.
Usage:
  python x17_ts.py check  --teacher T.pt
  python x17_ts.py train  --teacher T.pt|none --seed S --out DIR [--E0 231 --E1 100]"""
import argparse, copy, json, math, os, sys, time
import numpy as np, torch
from x17_common import build
from mace.tools import torch_geometric
from mace.modules.utils import get_outputs
from mace_scf.electrostatics.loss import _LOSS_FUNCTIONS
from mace_scf.utils.load_data import load_train_valid_sets_from_xyz
import x17_eval as EV

ap = argparse.ArgumentParser()
ap.add_argument("cmd", choices=["check", "train"]); ap.add_argument("--teacher", required=True)
ap.add_argument("--seed", type=int, default=2026101902); ap.add_argument("--out", default="ts_out")
ap.add_argument("--E0", type=int, default=231); ap.add_argument("--E1", type=int, default=100)
A = ap.parse_args()
args, device, student, train_set, valid_set = build(seed=A.seed, order=2)
a2 = copy.deepcopy(args); a2.valid_file = args.test_file
_, test_set, _, _, _ = load_train_valid_sets_from_xyz(a2, a2.config_type_weights)
teacher = None
if A.teacher != "none":
    _, _, teacher, _, _ = build(seed=A.seed, order=2)
    teacher.load_state_dict(torch.load(A.teacher, map_location=device)); teacher.eval()
    for p in teacher.parameters(): p.requires_grad_(False)


def one(d):
    return next(iter(torch_geometric.dataloader.DataLoader(dataset=[d], batch_size=1, shuffle=False))).to(device)


def teacher_parts(data, pos):
    """Teacher charge energy per graph at its own q*, built from teacher internals (no requires_grad side effects).
    Returns ech [G], x [N,4], mu [G], e_site [G], e_coul [G]; differentiable w.r.t. pos."""
    from mace.tools.scatter import scatter_sum
    t = teacher; G = data["ptr"].numel() - 1
    _, chi, eta, ev, al = t.site_parameters(data, pos)
    xs, mus, ecs = [], [], []
    for gi in range(G):
        sl = slice(int(data["ptr"][gi]), int(data["ptr"][gi + 1])); cell = data["cell"][3 * gi: 3 * gi + 3]
        pbc = data["pbc"][3 * gi: 3 * gi + 3] if data["pbc"].numel() == 3 * G else data["pbc"]
        q0 = data["total_charge"][gi] if "total_charge" in data else torch.zeros((), dtype=pos.dtype)
        x, mu = t.solve_graph(pos[sl], cell, pbc, chi[sl], eta[sl], ev[sl], al[sl], q0)
        xs.append(x); mus.append(mu); ecs.append(t.coulomb_graph(x, pos[sl], cell, pbc).reshape(()))
    x = torch.cat(xs); q, p = x[:, 0], x[:, 1:]
    site = chi * q + 0.5 * eta * q * q - (ev * p).sum(-1) + 0.5 * (p * p).sum(-1) / al
    es = scatter_sum(site, data["batch"], dim=0, dim_size=G); ec = torch.stack(ecs)
    return es + ec, x, torch.stack(mus), es, ec


def teacher_charge(bd, create_graph=False):
    """E_ch^T and F_ch^T = -dE_ch/dR for one or more graphs (teacher frozen)."""
    pos = bd["positions"].detach().clone().requires_grad_(True)
    ech, x, mu, es, ec = teacher_parts(bd, pos)
    f = -torch.autograd.grad(ech.sum(), pos, create_graph=create_graph)[0]
    return ech, f, dict(density_coefficients=x, fermi_level=mu, site_energy=es, electrostatic_energy=ec)


class Composite(torch.nn.Module):
    """For evaluation: energy = student E_loc + teacher E_ch; charges/mu/multipoles from the teacher."""
    def __init__(self, s, t):
        super().__init__(); self.s, self.t = s, t; self.m = s.m
    def forward(self, data, training=False, compute_force=True, **kw):
        pos = data["positions"]; pos.requires_grad_(True)
        contrib = self.s.site_parameters(data, pos)[0]; eloc = contrib.sum(-1)
        if self.t is None:
            ech = torch.zeros_like(eloc); out = {}
        else:
            ech, x, mu, es, ec = teacher_parts(data, pos)
            out = dict(density_coefficients=x, fermi_level=mu, site_energy=es, electrostatic_energy=ec)
        e = eloc + ech
        f = -torch.autograd.grad(e.sum(), pos, create_graph=training)[0] if compute_force else None
        res = dict(out); res.update(energy=e, forces=f, contributions=contrib)
        if self.t is None:
            n = pos.shape[0]; res.update(density_coefficients=torch.zeros(n, 4, dtype=pos.dtype, device=pos.device),
                                         fermi_level=torch.zeros_like(e), electrostatic_energy=torch.zeros_like(e), site_energy=torch.zeros_like(e))
        return res


comp = Composite(student, teacher)

if A.cmd == "check":
    d = [x for x in train_set if int(round(float(x.m2_role))) == 1][0]
    b = one(d); bd = b.to_dict()
    o = comp(bd, compute_force=True); F = o["forces"].detach()
    h = 1e-4; errs = []
    for flat in torch.argsort(F.abs().reshape(-1), descending=True)[:4].tolist():
        a, c = divmod(flat, 3); v = []
        for s in (1, -1):
            b2 = one(d).to_dict(); b2["positions"] = b2["positions"].detach().clone(); b2["positions"][a, c] += s * h
            v.append(float(comp(b2, compute_force=False)["energy"].detach()))
        fd = -(v[0] - v[1]) / (2 * h); errs.append(abs(fd - float(F[a, c])) / abs(float(F[a, c])))
    print("(i) composite F vs FD max rel:", max(errs))
    ot = teacher(one(d).to_dict(), compute_force=False)
    print("(ii) Q/mu bitwise equal teacher:", torch.equal(o["density_coefficients"].detach(), ot["density_coefficients"].detach()),
          torch.equal(o["fermi_level"].detach(), ot["fermi_level"].detach()),
          " max|dx|", float((o["density_coefficients"].detach() - ot["density_coefficients"].detach()).abs().max()),
          " |dmu|", float((o["fermi_level"].detach() - ot["fermi_level"].detach()).abs().max()))
    ech, fch, _ = teacher_charge(one(d).to_dict())
    eloc = student.site_parameters(one(d).to_dict(), one(d).positions)[0].sum()
    print("(iii) E_comp - (E_loc + E_ch):", abs(float(o["energy"].detach()) - float(eloc + ech.sum())))
    sys.exit(0)

# ------------------------------------------------------------------ residual targets
os.makedirs(A.out, exist_ok=True)
log = open(os.path.join(A.out, "train.log"), "a")
def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); log.write(s + "\n"); log.flush()


def residualise(ds):
    out = []
    for d in ds:
        d2 = copy.copy(d)
        if teacher is not None:
            ech, fch, _ = teacher_charge(one(d).to_dict())
            d2.energy = (d.energy.to(device) - ech.detach().view(d.energy.shape)).cpu()
            d2.forces = (d.forces.to(device) - fch.detach()).cpu()
        out.append(d2)
    return out


t0 = time.time()
tr, va, te = residualise(train_set), residualise(valid_set), residualise(test_set)
P("residual targets built in", round(time.time() - t0), "s; teacher", A.teacher)
gen = torch.Generator(); gen.manual_seed(A.seed)
loader = torch_geometric.dataloader.DataLoader(dataset=tr, batch_size=4, shuffle=True, drop_last=True, generator=gen)
params = list(student.parameters())
opt = torch.optim.Adam(params, lr=0.01, amsgrad=True)
plateau = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.8, patience=15)
ema = {k: v.detach().clone() for k, v in student.state_dict().items()}


def s_out(bd, training):
    pos = bd["positions"]; pos.requires_grad_(True)
    contrib = student.site_parameters(bd, pos)[0]; e = contrib.sum(-1)
    f = -torch.autograd.grad(e.sum(), pos, create_graph=training)[0]
    return dict(energy=e, forces=f)


def evalset(ds, wE, wF):
    ae = af = ng = nf = 0.0; L = 0.0
    for b in torch_geometric.dataloader.DataLoader(dataset=ds, batch_size=8, shuffle=False):
        b = b.to(device); o = s_out(b.to_dict(), False); nat = (b.ptr[1:] - b.ptr[:-1]).to(o["energy"].dtype)
        ae += float(((o["energy"].detach() - b.energy.view(-1)) / nat).abs().sum()); ng += len(nat)
        af += float((o["forces"].detach() - b.forces).abs().sum()); nf += b.forces.numel()
        L += float((wE * _LOSS_FUNCTIONS["energy_per_atom"](b, o) + wF * _LOSS_FUNCTIONS["forces"](b, o)).detach()) * len(nat)
    return dict(E_mae_meV=1000 * ae / ng, F_mae_meV=1000 * af / nf, loss=L / ng)


def with_ema(fn):
    raw = {k: v.detach().clone() for k, v in student.state_dict().items()}; student.load_state_dict(ema)
    try: return fn()
    finally: student.load_state_dict(raw)


hist = []
for ep in range(A.E0 + A.E1):
    s1 = ep >= A.E0; wE, wF = (1000.0, 100.0) if s1 else (1.0, 100.0)
    if ep == A.E0:
        for g in opt.param_groups: g["lr"] = 0.001
        plateau = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.8, patience=15)
    student.train()
    for b in loader:
        b = b.to(device); o = s_out(b.to_dict(), True)
        L = wE * _LOSS_FUNCTIONS["energy_per_atom"](b, o) + wF * _LOSS_FUNCTIONS["forces"](b, o)
        opt.zero_grad(set_to_none=True); L.backward(); torch.nn.utils.clip_grad_norm_(params, 10.0); opt.step()
        with torch.no_grad():
            for k, v in student.state_dict().items():
                if v.dtype.is_floating_point: ema[k].mul_(0.99).add_(v.detach(), alpha=0.01)
                else: ema[k].copy_(v)
    rep = with_ema(lambda: evalset(va, wE, wF)); plateau.step(rep["loss"]); rep.update(epoch=ep, lr=opt.param_groups[0]["lr"], t=time.time() - t0)
    hist.append(rep)
    if ep % 10 == 0 or ep == A.E0 + A.E1 - 1: P(json.dumps(rep))
student.load_state_dict(ema); student.eval()
torch.save(student.state_dict(), os.path.join(A.out, "student_ema.pt"))
test = evalset(te, 1000.0, 100.0); P("TEST composite (= student on residual targets):", test)
res = EV.evaluate(comp, device)
json.dump(dict(config=vars(A), hist=hist, test=test, eval=res), open(os.path.join(A.out, "result.json"), "w"), indent=1)
P("DONE")
