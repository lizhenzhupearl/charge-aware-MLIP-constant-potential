"""X15 R1b variant (c) unit tests (run in x15_train/r1b, GPU or CPU). M1b settings from env X15_M1B (JSON).
 (i)  exactness: (c) with (b)'s weights and the charge-input row zeroed reproduces (b) exactly on the fit batch
      (8 labelled stacks + 16 isolated layers): scf_step map output at a fixed density, and the full training
      wrapper outputs (energy, forces, density, Fermi level). Sanity: a non-zero charge row changes the map.
 (ii) finite differences (T3 style): linearize_solve gradients (M1b forward, forces on) of the layer_pair_moment and
      layer_charge losses and the energy w.r.t. parameters INCLUDING the charge-input row, on the La D15 triplet,
      vs central FD with the SCF re-converged by M1b at tol 1e-13; threshold 1e-2 (as T3).
 Base weights: the trained (b) snapshot diag/ckpt/state_mlp_2026101902_step0050.pt (non-trivial response), so the
 test exercises a realistic map; the charge row is set to a random N(0, 1) row (e3nn init scale).
Usage: python tests_c.py <out.json>
"""
import json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, "/path/to/repo/mlip/training/x15_tests")
sys.path.insert(0, HERE)
import numpy as np
import torch
import x15_patches as P
import x15_r1_m2 as M

M.apply_all_r1(os.path.join(HERE, "m2_labels.json"), 2026101902)
import x15_m1b as M1B
M1B_OVR = json.loads(os.environ.get("X15_M1B", "{}"))
M1B.apply_m1b(**M1B_OVR)
import x15_charge_update as XCU
import mace.data
import mace.modules
from mace import tools
from mace.tools import torch_geometric
import mace_scf.utils as msu
import mace_scf.utils.run_train_utils as RTU
from mace_scf.utils.check_args import check_config_conflicts
from mace_scf.utils.load_data import load_train_valid_sets_from_xyz
from mace_scf.electrostatics.loss import _LOSS_FUNCTIONS
from mace_scf.utils.model_training_wrappers import FixedPointWrapper
from mace_scf.electrostatics.fixed_point_options import validate_fixed_point_scf_options, FIXED_POINT_SCF_DEFAULTS

OUT = sys.argv[1]
RESULTS = []
FB = {"n": 0}
_orig_unroll = FixedPointWrapper._forward_unroll_scf


def _count(self, *a, **k):
    FB["n"] += 1
    return _orig_unroll(self, *a, **k)


FixedPointWrapper._forward_unroll_scf = _count


def check(name, ok, detail=""):
    RESULTS.append(dict(name=name, ok=bool(ok), detail=str(detail)))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}  {detail}", flush=True)


CFG = json.load(open(os.path.join(HERE, "r1_config.json")))
STATE = {}


def build(kind):
    argv = list(CFG["argv"])
    if XCU.UPDATE_CONFIGS[kind] is not None:
        argv += ["--fixedpoint_update_config", repr(XCU.UPDATE_CONFIGS[kind])]
    args = msu.extended_arg_parser().parse_args(argv)
    check_config_conflicts(args)
    tools.set_seeds(args.seed)
    device = tools.init_device(args.device)
    tools.set_default_dtype(args.default_dtype)
    if "train_set" not in STATE:
        args.key_specification = mace.data.KeySpecification()
        hd = next(iter(args.heads.values()))
        args.key_specification.update(info_keys=hd.get("info_keys", {}), arrays_keys=hd.get("arrays_keys", {}))
        STATE["train_set"], _, STATE["z_table"], STATE["ae"], _ = load_train_valid_sets_from_xyz(args, args.config_type_weights)
    tl = torch_geometric.dataloader.DataLoader(dataset=STATE["train_set"], batch_size=args.batch_size, shuffle=True, drop_last=True)
    args.avg_num_neighbors = mace.modules.compute_avg_num_neighbors(tl)
    ac = RTU.get_formal_charges(args.model, args.formal_charges_from_data, args.atomic_formal_charges, STATE["z_table"])
    args.fermi_level_offset = RTU.get_fermi_level_offset(tl, args, device)
    args.field_feature_norms = RTU.get_field_feature_norms(tl, args, device, fermi_level_offset=args.fermi_level_offset)
    args.atom_density_scaling = RTU.get_atom_density_scaling(tl, args, device, z_table=STATE["z_table"])
    model = RTU.build_model(args=args, z_table=STATE["z_table"], atomic_energies=STATE["ae"], atomic_charges=ac, train_loader=tl).to(device)
    return model, args, device


mb, args, device = build("mlp")
mc, _, _ = build("charge")
print("(c) update block:", type(mc.field_dependent_charges_map).__name__, mc.field_dependent_charges_map.nonlinearity.mlp, flush=True)
mb.load_state_dict(torch.load("diag/ckpt/state_mlp_2026101902_step0050.pt", map_location=device))
XCU.copy_b_into_c(mb, mc)
fit = [d for d in STATE["train_set"] if int(round(float(d.m2_role))) in (1, 2, 3)]
batch = next(iter(torch_geometric.dataloader.DataLoader(dataset=fit, batch_size=24, shuffle=False))).to(device)
BD = batch.to_dict()
fpo = args.train_schedule[0]["fixed_point_training_options"]
OA = {"energy": True, "forces": True, "virials": False, "stress": False, "polarizability": False}

# ------------------------------------------------------------------ (i) exactness
with torch.enable_grad():
    outs = {}
    for name, m in (("b", mb), ("c", mc)):
        ls = m.local_part(BD)
        q0_ = ls.field_independent_charge_density.detach()
        p = q0_ + 0.05 * torch.randn(q0_.shape, generator=torch.Generator().manual_seed(1), dtype=q0_.dtype).to(q0_.device)
        ff = m.features_from_fermi_level(BD["batch"], ls.positions, BD["fermi_level"])
        fd, _ = m.scf_step(BD, ls, p, p, ff)
        outs[name] = fd.detach()
d_map = float((outs["b"] - outs["c"]).abs().max())
check("(i) map: (c) with zeroed charge row == (b) at a perturbed density", d_map < 1e-12, f"max|diff| {d_map:.2e}")
res = {}
for name, m in (("b", mb), ("c", mc)):
    w = msu.make_model_wrapper(model=m, optimizer=None, output_args=OA, fixed_point_training_options=fpo)
    o = w(m, dict(BD), training=False)
    res[name] = {k: o[k].detach().clone() for k in ("energy", "forces", "density_coefficients", "fermi_level")}
    for p_ in m.parameters():
        p_.grad = None
diffs = {k: float((res["b"][k] - res["c"][k]).abs().max()) for k in res["b"]}
# control: (b) against itself, second run (same model, same input) -> run-to-run floating-point noise level
w = msu.make_model_wrapper(model=mb, optimizer=None, output_args=OA, fixed_point_training_options=fpo)
o = w(mb, dict(BD), training=False)
noise = {k: float((res["b"][k] - o[k].detach()).abs().max()) for k in res["b"]}
for p_ in mb.parameters():
    p_.grad = None
ok_i = all(diffs[k] <= max(1e-10, 10 * noise[k]) for k in diffs)
check("(i) full wrapper outputs (energy, forces, density, mu): (c)-vs-(b) within 1e-10 or within 10x the (b)-vs-(b) rerun noise",
      ok_i, "c-b " + json.dumps({k: f"{v:.1e}" for k, v in diffs.items()}) + " | b-b rerun " + json.dumps({k: f"{v:.1e}" for k, v in noise.items()}))
with torch.no_grad():
    lay0 = mc.field_dependent_charges_map.nonlinearity.mlp[0]
    C = lay0.weight.shape[0] - 1
    lay0.weight[C] = torch.randn(lay0.weight.shape[1], generator=torch.Generator().manual_seed(7)).to(lay0.weight)
with torch.enable_grad():
    ls = mc.local_part(BD)
    ff = mc.features_from_fermi_level(BD["batch"], ls.positions, BD["fermi_level"])
    p = ls.field_independent_charge_density.detach().clone().requires_grad_(True)
    fd, _ = mc.scf_step(BD, ls, p, p, ff)
    d_after = float((fd.detach() - outs["c"]).abs().max())
    g = torch.autograd.grad(fd.sum(), p)[0]
check("(i) sanity: a non-zero charge row changes the map and dF/dq_i != 0", d_after > 1e-6 and float(g[:, 0].abs().max()) > 0,
      f"max|change| {d_after:.2e}, max|dF/dq| {float(g[:, 0].abs().max()):.2e}")

# ------------------------------------------------------------------ (ii) finite differences, (c) with random charge row
# env X15_FD_KIND=mlp: run (ii) on the (b) model (step-50 snapshot) instead -> T3-style check of MLPNonLinearity with M1b
FD_KIND = os.environ.get("X15_FD_KIND", "charge")
if FD_KIND == "mlp":
    mc = mb
LAB = json.load(open(os.path.join(HERE, "m2_labels.json")))["stacks"]
sname = "X2_physics_probe/LaFeAsO/D+15.00"
roles = [int(round(float(x))) for x in batch.m2_role]; grps = [int(round(float(x))) for x in batch.m2_group]
gid = M.LABELS[sname]["group"]
idx = [k for k in range(24) if grps[k] == gid]
tb = next(iter(torch_geometric.dataloader.DataLoader(dataset=[fit[k] for k in idx], batch_size=3, shuffle=False))).to(device)
T3D = tb.to_dict()


def scalars(d, out):
    M.STATE["training_step"] = True
    try:
        return {"layer_pair_moment": _LOSS_FUNCTIONS["layer_pair_moment"](d, out), "layer_charge": _LOSS_FUNCTIONS["layer_charge"](d, out),
                "energy": out["energy"].sum()}
    finally:
        M.STATE["training_step"] = False; M.RECORD.clear()


def converged(d):
    M1B.apply_m1b(**dict(M1B_OVR, max_steps=1000, safe_solve=True))
    try:
        with torch.enable_grad():
            ls = mc.local_part(d)
            opts = validate_fixed_point_scf_options({"num_scf_steps": 1000, "scf_tolerance": 1e-13, "mixing_parameter": 0.1,
                                                     "constant_charge": True}, FIXED_POINT_SCF_DEFAULTS)
            r = M1B.converge_constant_charge_m1b(mc, d, ls, ls.field_independent_charge_density.detach().clone(), d["fermi_level"].clone(), opts)
            assert r.status == "converged", r.status
            p, mu = r.density.detach(), r.fermi_level.detach()
            ff = mc.features_from_fermi_level(d["batch"], ls.positions, mu)
            _, field_feats = mc.scf_step(d, ls, p, p, ff)
            out = mc.build_observables(d, ls, p, mu, field_feats, training=False)
        return {k: float(v) for k, v in scalars(d, {"density_coefficients": p, "energy": out["energy"]}).items()}
    finally:
        M1B.apply_m1b(**M1B_OVR)


for p_ in mc.parameters():
    p_.requires_grad_(True)
w = msu.make_model_wrapper(model=mc, optimizer=None, output_args=OA, fixed_point_training_options=fpo)
fb0 = FB["n"]
out = w(mc, dict(T3D), training=True)
li = M1B.converge_constant_charge_m1b.last_info
check("(ii) forward on the triplet: M1b converged, no fallback", li["status"] == "converged" and FB["n"] == fb0, f"{li['status']} in {li['steps']}")
sc = scalars(T3D, out)
named = dict(mc.named_parameters())
chosen = ["field_dependent_charges_map.nonlinearity.mlp.layer0.weight", "field_dependent_charges_map.nonlinearity.mlp.layer1.weight",
          "field_dependent_charges_map.potential_embedding.prod" , "lr_source_maps.0", "interactions.0"]
print("available parameter prefixes:", sorted({".".join(n.split(".")[:3]) for n in named})[:40], flush=True)
chosen = [next((n for n in named if n.startswith(c)), None) for c in chosen]
missing = [c for c, n in zip(["mlp.layer0", "mlp.layer1", "potential_embedding.prod", "lr_source_maps.0", "interactions.0"], chosen) if n is None]
if missing:
    print("parameters not found (skipped):", missing, flush=True)
chosen = [n for n in chosen if n is not None]
grads = {k: torch.autograd.grad(v, [named[n] for n in chosen], retain_graph=True, allow_unused=True) for k, v in sc.items()}
for p_ in mc.parameters():
    p_.requires_grad_(False)
base = converged(T3D)
print("FD base " + json.dumps(base), flush=True)
worst = 0.0
rows = []
for k in sc:
    for n, g in zip(chosen, grads[k]):
        if g is None:
            print(f"  {n:<62} {k:<18} no gradient path"); continue
        if n.endswith("mlp.layer0.weight") and FD_KIND == "charge":
            sub = g[C]                                      # the charge-input row
            j = int(torch.argmax(sub.abs())); i = C * g.shape[1] + j; tag = f"[charge row, col {j}]"
        else:
            i = int(torch.argmax(g.reshape(-1).abs())); tag = f"[{i}]"
        ga = float(g.reshape(-1)[i]); wv = named[n].data.view(-1); fds = []
        for h in (1e-4, 1e-5):
            w0 = float(wv[i]); wv[i] = w0 + h; fp = converged(T3D)[k]; wv[i] = w0 - h; fm = converged(T3D)[k]; wv[i] = w0
            fds.append((fp - fm) / (2 * h))
        rel = min(abs(ga - f) / max(abs(ga), abs(f)) if max(abs(ga), abs(f)) > 1e-10 else 0.0 for f in fds)
        worst = max(worst, rel)
        rows.append(dict(param=n + tag, scalar=k, analytic=ga, fd=fds, rel=rel))
        print(f"  {n + tag:<75} {k:<18} analytic {ga: .6e}  FD {fds[0]: .6e} / {fds[1]: .6e}  rel {rel:.1e}", flush=True)
check(f"(ii) linearize_solve FD gradients ({FD_KIND} model{', incl. the charge-input row' if FD_KIND == 'charge' else ''}) (<= 1e-2)", worst <= 1e-2, f"worst rel {worst:.1e}")
n_fail = sum(not r["ok"] for r in RESULTS)
print(f"\n(c) tests: {len(RESULTS) - n_fail}/{len(RESULTS)} passed; M1b {M1B_OVR}", flush=True)
json.dump(dict(results=RESULTS, fd=rows, m1b=M1B_OVR), open(OUT, "w"), indent=1)
