"""X19 variant (mlip/X19_pair_per_gap_protocol.md): planar Q label plus the induced potential difference dphi between the
layer centres at every labelled stack. Only change against x17c2_step3p.py: the dphi term added to the Q label loss.
"""
"""PLANAR-Q variant of x17c2_step3.py (protocol mlip/X17_planarQ_protocol.md): the only change is the model-side layer charge
in the Q label loss (planar-integrated induced charge, x17_planar.py) instead of the monopole sum.
"""
"""C2 port of x17_step3.py (protocol mlip/C2_metal_slabs_protocol.md, "C2 MLIP training with error-source separation").
Changes vs x17_step3.py: system selected by X17_CFG / X17_LABELS / X17_NFIT (x17_common); Delta mu label from --dmu;
B2 labels from the C2 json (D10-cell charged slabs, geometry embedded); final evaluation x17c2_eval. Recipe unchanged.

Original docstring:
Step 3: full training of X17-2 (plan mlip/X17_audit_and_plan_2026-10-24.md; labels from B1/B2; protocol to be
pre-registered in EXPERIMENTS before any run).

Data: R1 train/valid/test (360/50/48), R1 key specification, E0s and backbone hyper-parameters (x17_common.build).
Schedule (as R1): stage s0 epochs [0, E0) lr 0.01, loss E/atom 1 + F 100; stage s1 [E0, E0+E1) lr 0.001, E/atom 1000 + F 100;
Adam amsgrad, ReduceLROnPlateau(factor 0.8, patience 15) on the valid E/F loss, EMA 0.99 (evaluated), clip 10.
Regular steps: E/F on batches of 4 drawn from all 360 training configs (each config once per epoch; no over-weighting).
Label step every K regular steps (mode 'full'): one extra optimiser step on the label batch only (no E/F there):
  w_lab * [ relative layer charge (8 labelled stacks) + relative Delta mu_s (2 D15 stacks)           (B1)
            + mean over charged isolated layers of ((W_model - W_DFT)/W_scale)^2 ]                      (B2, if --b2)
  W_model = phi_vac - mu (graph with total_charge q; phi_vac = planar potential at layer centre + c/2, G = 0 dropped,
  the same convention as the DFT label E_F - V_LOCPOT(z_vac)).
Mode 'efonly': no label steps (TCCP-type E/F-only control).
Checkpoint every epoch (atomic rename); a restart with the same --out resumes automatically.
Usage: python x17_step3.py --seed S --mode full|efonly --out DIR [--b2 b2_labels.json --b2_train_q ...] [--K 18]"""
import argparse, json, math, os, sys, time
import numpy as np
import torch
from ase import Atoms
from ase.io import read
from x17_common import build, fit_batch
from mace.tools import torch_geometric
from mace_scf.electrostatics.loss import _LOSS_FUNCTIONS
import x15_patches as XP
import x15_r1_m2 as M
import x17_eval as EV
import x17c2_eval as EV2

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--mode", choices=["full", "efonly"], required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--K", type=int, default=18)
ap.add_argument("--w_lab", type=float, default=100.0)
ap.add_argument("--E0", type=int, default=231)
ap.add_argument("--E1", type=int, default=100)
ap.add_argument("--b2", default=None)
ap.add_argument("--b2_train_q", default="-0.15,-0.05,0.00,0.05,0.30")
ap.add_argument("--W_scale", type=float, default=0.1)            # eV; relative scale of the W residual
ap.add_argument("--label_comps", default="AlPt")      # compounds whose stacks get Q / Delta mu labels (T-A)
ap.add_argument("--b2_comps", default="Al,Pt")         # compounds whose isolated layers get W labels (T-A)
ap.add_argument("--dmu", default="AlPt:1.571")                   # Delta mu_iso label (eV), C2_dft_analysis.json
ap.add_argument("--r_max", type=float, default=None)          # None = R1 value (5.0)
ap.add_argument("--max_steps", type=int, default=0)              # >0: smoke test (stop after this many regular steps)
A = ap.parse_args()
os.makedirs(A.out, exist_ok=True)
log = open(os.path.join(A.out, "train.log"), "a")
def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); log.write(s + "\n"); log.flush()

args, device, model, train_set, valid_set = build(seed=A.seed, order=2, r_max=A.r_max)
P("config", vars(A), "r_max", float(model.m.r_max), "n_train", len(train_set), "n_valid", len(valid_set))
DL = lambda ds, bs, sh: torch_geometric.dataloader.DataLoader(dataset=ds, batch_size=bs, shuffle=sh, drop_last=sh)
gen = torch.Generator(); gen.manual_seed(A.seed)
train_loader = torch_geometric.dataloader.DataLoader(dataset=train_set, batch_size=4, shuffle=True, drop_last=True, generator=gen)
valid_loader = DL(valid_set, 8, False)

# ------------------------------------------------------------------ label batch (B1) and Coulomb Hessians of the D15 stacks
fit, fitb = fit_batch(train_set, device)
ref = fitb.to_dict()
role = ref["m2_role"].view(-1).round().long(); grp = ref["m2_group"].view(-1).round().long()
DMU = {c: float(v) for c, v in (x.split(":") for x in A.dmu.split(",")) if c in A.label_comps.split(",")}
gl, _ = XP._layer_index(ref)
import x17_planar as PL                      # planar-Q label (mlip/X17_planarQ_protocol.md, section 2)
PLS = PL.setup(ref, role, grp, gl, M.ROLE)
PL.setup_dphi(ref, PLS, gl)
_AN = {st["D"]: st for st in json.load(open(os.path.join(os.environ["X17C2_DIR"], "C2_dft_analysis.json")))["stacks"]}
def _dphi_ref(s):                              # dphi_DFT = Q_DFT (g - delta_DFT) / (2 eps0 A), C2_dft_analysis.json
    D = int(round(float(M.GROUP_NAME(int(grp[s])).split("D")[-1])))
    return _AN[D]["Q"] * (PLS[s]["g_up"] - _AN[D]["delta"]) / (2 * EV.EPS0 * PLS[s]["area"])
DPHI_REF = {s: _dphi_ref(s) for s in PLS}
P('dphi_DFT (V) per labelled stack:', {M.GROUP_NAME(int(grp[s])): round(v, 4) for s, v in DPHI_REF.items()})
LAST = {}


def coulomb_J(pos, cell, pbc):
    n = pos.shape[0]
    x0 = torch.zeros(n, 4, dtype=pos.dtype, device=device, requires_grad=True)
    g = torch.autograd.grad(model.coulomb_graph(x0, pos, cell, pbc), x0, create_graph=True)[0].reshape(-1)
    return torch.vmap(lambda v: torch.autograd.grad(g, x0, v, retain_graph=True)[0].reshape(-1), chunk_size=32)(
        torch.eye(4 * n, dtype=pos.dtype, device=device)).detach()


JC = {}
for gi in range(len(role)):
    if role[gi] == 1 and M.GROUP_NAME(int(grp[gi])).endswith("D+15.00"):
        comp = M.GROUP_NAME(int(grp[gi])).split("/")[1]
        if comp not in DMU:
            continue
        sl = slice(int(ref["ptr"][gi]), int(ref["ptr"][gi + 1])); n = sl.stop - sl.start
        J = coulomb_J(ref["positions"][sl].detach(), ref["cell"][3 * gi: 3 * gi + 3], ref["pbc"][3 * gi: 3 * gi + 3])
        layer = gl[sl] - 2 * gi
        C = torch.zeros(2, 4 * n, dtype=J.dtype, device=device)
        C[0, 4 * torch.where(layer == 0)[0]] = 1.0; C[1, 4 * torch.where(layer == 1)[0]] = 1.0
        JC[comp] = (sl, J, C, n)
assert set(JC) == set(DMU)


def dmu_slope(out, comp):                       # -(lambda_cat - lambda_an) of the layer-constrained solve at Q = 0 (Step A)
    sl, J, C, n = JC[comp]
    chi, eta, ev, al = out["chi"][sl], out["eta"][sl], out["e_drive"][sl], out["alpha"][sl]
    H = torch.diag(torch.cat([eta.view(n, 1), (1.0 / al).view(n, 1).expand(n, 3)], 1).reshape(-1))
    b = torch.cat([chi.view(n, 1), -ev], 1).reshape(-1); m = 4 * n
    K = torch.zeros(m + 2, m + 2, dtype=J.dtype, device=device)
    K[:m, :m] = J + H; K[:m, m:] = -C.T; K[m:, :m] = C
    sol = torch.linalg.solve(K, torch.cat([-b, torch.zeros(2, dtype=J.dtype, device=device)]))
    return -(sol[m] - sol[m + 1])


def b1_loss(out):
    rows = [s for s in range(len(role)) if role[s] == 1 and M.GROUP_NAME(int(grp[s])).split("/")[1] in DMU]
    idx = torch.tensor(rows, device=device)
    Qp = PL.planar_Q(PLS, out["density_coefficients"], rows); Qref = ref["layer_charge_ref"].view(-1, 2)[idx][:, 0]
    lq = (2.0 * (Qp - Qref) ** 2 / Qref ** 2).mean()        # one number per stack; weight 2 = the two layers of the old loss
    dref = torch.tensor([DPHI_REF[s] for s in rows], dtype=Qp.dtype, device=device)
    lphi = (((PL.dphi(PLS, out["density_coefficients"], rows) - dref) / dref) ** 2).mean()
    LAST["lab_phi"] = float(lphi.detach()); lq = lq + lphi          # X19: the pair (Q_pl, dphi) at every labelled gap
    dm = {c: dmu_slope(out, c) for c in DMU}
    lmu = torch.stack([((dm[c] - DMU[c]) / DMU[c]) ** 2 for c in DMU]).mean()
    return lq, lmu, {c: float(v) for c, v in dm.items()}


# ------------------------------------------------------------------ B2: charged isolated layers, W = phi_vac - mu
def phi_at(posz, q, dz, c, A_, zev, nz=4000, sig=1.5):
    z = torch.arange(nz, dtype=q.dtype, device=q.device) * c / nz
    n = torch.zeros(nz, dtype=q.dtype, device=q.device)
    for k in (-1, 0, 1):
        u = z[None, :] - posz[:, None] - k * c
        g = torch.exp(-0.5 * (u / sig) ** 2) / (math.sqrt(2 * math.pi) * sig)
        n = n + (q[:, None] * g + dz[:, None] * (u / sig ** 2) * g).sum(0)
    n = n / A_
    G = 2 * math.pi * torch.fft.fftfreq(nz, d=c / nz).to(q.device, q.dtype)
    nk = torch.fft.fft(n.to(torch.complex128)); ph = torch.zeros_like(nk)
    ph[1:] = nk[1:] / (G[1:] ** 2) / EV.EPS0
    phi = torch.real(torch.fft.ifft(ph))
    i = torch.floor(zev / (c / nz)).long() % nz; f = zev / (c / nz) - torch.floor(zev / (c / nz))
    return phi[i] * (1 - f) + phi[(i + 1) % nz] * f


B2 = []
if A.b2 and A.mode == "full":
    lab = json.load(open(A.b2))["labels"]
    trq = {round(float(x), 2) for x in A.b2_train_q.split(",")}
    for r in lab:
        if round(r["q"], 2) not in trq or r["el"] not in A.b2_comps.split(","):
            continue
        at = Atoms(r["symbols"], positions=r["positions"], cell=r["cell"], pbc=True)
        at.info.update(total_charge=float(r["q"]), fermi_level=0.0, external_field=np.zeros(3))
        at.arrays["molID"] = np.zeros(len(at), dtype=int)
        d = EV.mace_scf.data.ExtAtomicData.from_config(EV.mace.data.config_from_atoms(at, key_specification=EV.KS), z_table=EV._zt(model),
                                                         cutoff=float(model.m.r_max), atomic_multipoles_max_l=1, heads=["Default"])
        c = float(at.cell.lengths()[2]); A_ = float(np.linalg.norm(np.cross(at.cell[0], at.cell[1])))
        zc = EV.cm(at.positions[:, 2] % c, c)
        B2.append(dict(tag=f"{r['el']}_q{r['q']:+.2f}", data=d, c=c, A=A_, zv=(zc + c / 2) % c, W=r["W"], q=r["q"]))
    P("B2 label graphs:", len(B2), sorted(b["tag"] for b in B2))
b2_batch = next(iter(DL([b["data"] for b in B2], len(B2), False))).to(device) if B2 else None


def b2_loss(out):
    bd = b2_batch.to_dict(); x = out["density_coefficients"]; res = []
    for gi, b in enumerate(B2):
        sl = slice(int(bd["ptr"][gi]), int(bd["ptr"][gi + 1]))
        posz = torch.remainder(bd["positions"][sl, 2].detach(), b["c"])
        phv = phi_at(posz, x[sl, 0], x[sl, 2], b["c"], b["A"], torch.tensor(b["zv"], dtype=x.dtype, device=device))
        res.append((phv - out["fermi_level"][gi] - b["W"]) / A.W_scale)
    r = torch.stack(res)
    return (r ** 2).mean(), [float(v) * A.W_scale for v in r]


# ------------------------------------------------------------------ optimiser, EMA, checkpoint
opt = torch.optim.Adam(model.parameters(), lr=0.01, amsgrad=True)
plateau = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.8, patience=15)
ema = {k: v.detach().clone() for k, v in model.state_dict().items()}
state = dict(epoch=0, step=0, best=float("inf"), hist=[])
ck = os.path.join(A.out, "checkpoint.pt")
if os.path.exists(ck):
    c = torch.load(ck, map_location=device)
    model.load_state_dict(c["model"]); opt.load_state_dict(c["opt"]); plateau.load_state_dict(c["plateau"])
    ema = c["ema"]; state = c["state"]; gen.set_state(c["gen"].cpu())
    P(f"RESUMED at epoch {state['epoch']} step {state['step']}")


def save_ck():
    tmp = ck + ".tmp"
    torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), plateau=plateau.state_dict(), ema=ema, state=state,
                    gen=gen.get_state()), tmp)
    os.replace(tmp, ck)


def ef_loss(batch, out, wE, wF):
    return wE * _LOSS_FUNCTIONS["energy_per_atom"](batch, out) + wF * _LOSS_FUNCTIONS["forces"](batch, out)


def ema_update():
    with torch.no_grad():
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point: ema[k].mul_(0.99).add_(v.detach(), alpha=0.01)
            else: ema[k].copy_(v)


def with_ema(fn):
    raw = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(ema)
    try: return fn()
    finally: model.load_state_dict(raw)


def validate(wE, wF):
    model.eval(); se_e = se_f = ae_e = ae_f = n_at = n_g = nf = 0.0; L = 0.0
    for b in valid_loader:
        b = b.to(device); out = model(b.to_dict(), training=False, compute_force=True)
        nat = (b.ptr[1:] - b.ptr[:-1]).to(out["energy"].dtype)
        de = (out["energy"].detach() - b.energy.view(-1)) / nat; df = out["forces"].detach() - b.forces
        se_e += float((de ** 2).sum()); ae_e += float(de.abs().sum()); n_g += len(nat)
        se_f += float((df ** 2).sum()); ae_f += float(df.abs().sum()); nf += b.forces.numel()
        L += float(ef_loss(b, out, wE, wF).detach()) * len(nat)
    rep = dict(E_rmse_meV=1000 * math.sqrt(se_e / n_g), F_rmse_meV=1000 * math.sqrt(se_f / nf), E_mae_meV=1000 * ae_e / n_g, F_mae_meV=1000 * ae_f / nf, loss=L / n_g)
    if A.mode == "full":
        out = model(fitb.to_dict(), training=False, compute_force=False)
        lq, lmu, dm = b1_loss(out); rep.update(lab_q=float(lq), lab_mu=float(lmu), dmu_s=dm, lab_phi=LAST.get("lab_phi"))
        if B2:
            ob = model(b2_batch.to_dict(), training=False, compute_force=False)
            lw, rw = b2_loss(ob); rep.update(lab_W=float(lw), W_res_eV=[round(v, 3) for v in rw])
    return rep


t0 = time.time()
while state["epoch"] < A.E0 + A.E1:
    ep = state["epoch"]
    s1 = ep >= A.E0
    wE, wF = (1000.0, 100.0) if s1 else (1.0, 100.0)
    if ep == A.E0 and not state.get("s1_started"):
        for g in opt.param_groups: g["lr"] = 0.001
        plateau = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.8, patience=15); state["s1_started"] = True
    model.train()
    for batch in train_loader:
        batch = batch.to(device)
        out = model(batch.to_dict(), training=True, compute_force=True)
        L = ef_loss(batch, out, wE, wF)
        opt.zero_grad(set_to_none=True); L.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0); opt.step(); ema_update()
        state["step"] += 1
        if A.mode == "full" and state["step"] % A.K == 0:
            out = model(fitb.to_dict(), training=True, compute_force=False)
            lq, lmu, _ = b1_loss(out); Ll = lq + lmu
            if B2:
                ob = model(b2_batch.to_dict(), training=True, compute_force=False); lw, _ = b2_loss(ob); Ll = Ll + lw
            opt.zero_grad(set_to_none=True); (A.w_lab * Ll).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0); opt.step(); ema_update()
        if A.max_steps and state["step"] >= A.max_steps:
            P(f"smoke test: {state['step']} steps in {time.time() - t0:.1f} s ({(time.time() - t0) / state['step']:.2f} s/step incl. label steps)")
            rep = with_ema(lambda: validate(wE, wF)); P("valid (EMA):", rep); sys.exit(0)
    rep = with_ema(lambda: validate(wE, wF))
    plateau.step(rep["loss"] + (A.w_lab * (rep.get("lab_q", 0) + rep.get("lab_mu", 0) + rep.get("lab_W", 0)) if A.mode == "full" else 0))
    rep.update(epoch=ep, lr=opt.param_groups[0]["lr"], t=time.time() - t0); state["hist"].append(rep)
    P(json.dumps(rep))
    state["epoch"] += 1
    save_ck()
model.load_state_dict(ema)
torch.save(model.state_dict(), os.path.join(A.out, "final_ema_state.pt"))
import copy
from mace_scf.utils.load_data import load_train_valid_sets_from_xyz
a2 = copy.deepcopy(args); a2.valid_file = args.test_file
_, test_set, _, _, _ = load_train_valid_sets_from_xyz(a2, a2.config_type_weights)
valid_loader = DL(test_set, 8, False)
test = validate(1000.0, 100.0); P("TEST (EMA):", test)
res = EV2.evaluate(model, device, A.b2 or os.path.join(os.environ["X17C2_DIR"], "b2_labels_c2.json"))
json.dump(dict(config=vars(A), hist=state["hist"], test=test, eval=res), open(os.path.join(A.out, "result.json"), "w"), indent=1)
P("DONE")
