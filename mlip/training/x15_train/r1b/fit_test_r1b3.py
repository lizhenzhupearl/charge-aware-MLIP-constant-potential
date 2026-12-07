"""X15 R1b step 1b version (fit_test_r1b2.py): identical to fit_test_r1b.py except
  * SCF forward = x15_m1b.converge_constant_charge_m1b with overrides from env X15_M1B (JSON; {} == M1 exactly);
  * per optimizer step SCF metrics are recorded (Anderson status/steps/final max residual, linearize_solve post-solve
    density residual, fallback flag) -> history "scf";
  * env X15_SAVE_DIR: model state_dict saved at steps in SAVE_STEPS (for the SCF diagnosis).
--- step-1 docstring:
X15 R1b step 1: fitability test of the M2 labels (no E/F, no training run). Run in x15_train/r1b.

Question: can the update block represent the DFT D-dependence of delta (labelled gaps D 6/8/10/15)?
  (a) R1 update  : OneBodyVariableUpdate + BiasedLinearPotentialEmbedding + NoNonLinearity (mace-scf default)
  (b) R1b update : OneBodyVariableUpdate + BiasedLinearPotentialEmbedding + MLPNonLinearity
Everything else as R1: argv from r1_config.json (model, E0s, seed handling, Adam amsgrad param groups via
get_param_options, lr 0.01 = s0 lr, grad clip args.clip_grad), model built exactly like run_train.py (statistics from
the full train loader), FixedPointWrapper linearize_solve with forces on, M1 Anderson.
Objective: ONLY 1300 * layer_charge + 210 * layer_pair_moment on ONE full batch = the 8 labelled stacks + their 16
isolated layers (24 graphs), NSTEPS optimizer steps.
Report: M2 loss, Q/Q_ind and delta_model = 2 <P>/Q - (h_c + h_a) per labelled D, from an eval-mode pass (training=False).
Pass criterion (written before running, coordinator 2026-10-20): (b) reproduces delta_DFT at all 4 labelled D within
+-0.3 A with Q within 10 %, while (a) cannot (D-independent delta).
Usage: python fit_test_r1b.py <linear|mlp> <seed> <nsteps> <out.json>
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
SAVE_DIR = os.environ.get("X15_SAVE_DIR")
SAVE_STEPS = {0, 25, 50, 100, 150, 200, 250, 300}
SCFREC = {}
SAVED_FB = [0]
import mace.data
from mace import tools
from mace.tools import torch_geometric
import mace_scf.utils as msu
import mace_scf.utils.run_train_utils as RTU
from mace_scf.utils.check_args import check_config_conflicts
from mace_scf.utils.load_data import load_train_valid_sets_from_xyz
from mace_scf.electrostatics.loss import _LOSS_FUNCTIONS
from mace_scf.utils.model_training_wrappers import FixedPointWrapper

KIND, SEED, NSTEPS, OUT = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
FB = {"n": 0}
_orig_unroll = FixedPointWrapper._forward_unroll_scf


def _count(self, *a, **k):
    FB["n"] += 1
    return _orig_unroll(self, *a, **k)


FixedPointWrapper._forward_unroll_scf = _count
_orig_post = FixedPointWrapper._linearize_post_solve_residuals


def _post(self, *a, **k):
    r = _orig_post(self, *a, **k)
    SCFREC["post_density_residual"] = float(r[0])
    return r


FixedPointWrapper._linearize_post_solve_residuals = _post
CFG = json.load(open(os.path.join(HERE, "r1_config.json")))
argv = list(CFG["argv"])
i = argv.index("--seed"); argv[i + 1] = str(SEED)
import x15_charge_update as XCU                     # registers OneBodyChargeStateUpdate (variant (c))
if XCU.UPDATE_CONFIGS[KIND] is not None:
    argv += ["--fixedpoint_update_config", repr(XCU.UPDATE_CONFIGS[KIND])]
args = msu.extended_arg_parser().parse_args(argv)
check_config_conflicts(args)
tools.set_seeds(args.seed)
device = tools.init_device(args.device)
tools.set_default_dtype(args.default_dtype)
args.key_specification = mace.data.KeySpecification()
hd = next(iter(args.heads.values()))
args.key_specification.update(info_keys=hd.get("info_keys", {}), arrays_keys=hd.get("arrays_keys", {}))
train_set, valid_set, z_table, atomic_energies, _ = load_train_valid_sets_from_xyz(args, args.config_type_weights)
train_loader = torch_geometric.dataloader.DataLoader(dataset=train_set, batch_size=args.batch_size, shuffle=True, drop_last=True)
if args.compute_avg_num_neighbors:
    import mace.modules
    args.avg_num_neighbors = mace.modules.compute_avg_num_neighbors(train_loader)
atomic_charges = RTU.get_formal_charges(args.model, args.formal_charges_from_data, args.atomic_formal_charges, z_table)
args.fermi_level_offset = RTU.get_fermi_level_offset(train_loader, args, device)
args.field_feature_norms = RTU.get_field_feature_norms(train_loader, args, device, fermi_level_offset=args.fermi_level_offset)
args.atom_density_scaling = RTU.get_atom_density_scaling(train_loader, args, device, z_table=z_table)
model = RTU.build_model(args=args, z_table=z_table, atomic_energies=atomic_energies, atomic_charges=atomic_charges,
                        train_loader=train_loader).to(device)
print("update block:", type(model.field_dependent_charges_map).__name__, type(model.field_dependent_charges_map.nonlinearity).__name__,
      "params", tools.count_parameters(model), flush=True)
optimizer = torch.optim.Adam(**RTU.get_param_options(model, args))
for g in optimizer.param_groups:
    g["lr"] = 0.01

fit = [d for d in train_set if int(round(float(d.m2_role))) in (1, 2, 3)]
assert len(fit) == 24
batch = next(iter(torch_geometric.dataloader.DataLoader(dataset=fit, batch_size=24, shuffle=False))).to(device)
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
    return TRIPLETS[_order.pop(0)]
fpo = args.train_schedule[0]["fixed_point_training_options"]
wrapper = msu.make_model_wrapper(model=model, optimizer=optimizer, output_args={"energy": True, "forces": True, "virials": False,
                                 "stress": False, "polarizability": False}, fixed_point_training_options=fpo)
LAB = json.load(open(os.path.join(HERE, "m2_labels.json")))["stacks"]
G2N = {M.LABELS[n]["group"]: n for n in LAB}


def m2(bd, out):
    return 1300.0 * _LOSS_FUNCTIONS["layer_charge"](bd, out) + 210.0 * _LOSS_FUNCTIONS["layer_pair_moment"](bd, out)


def diag(training):
    bd = batch.to_dict()
    out = wrapper(model, bd, training=training)
    dens = out["density_coefficients"].detach()
    M.STATE["training_step"] = True
    L = float(m2(batch, {"density_coefficients": dens}))
    M.STATE["training_step"] = False; M.RECORD.clear()
    rows, PA, PB, _ = M.induced_pairs(batch, dens)
    Q = P.layer_charges(batch, dens)[:, 0]
    res = {}
    for k, s in enumerate(rows):
        lab = LAB[G2N[int(round(float(batch.m2_group[s])))]]
        q = float(Q[s]); Pm = 0.5 * float(PA[k] + PB[k])
        res[f"{lab['comp']}_D{lab['D']:02d}"] = dict(Q_ratio=q / lab["Q_ind"], delta_model=2 * Pm / q - lab["h_c"] - lab["h_a"],
                                                     delta_dft=lab["delta_ind"], PA=float(PA[k]), PB=float(PB[k]), P_ref=lab["P_ref"])
    return L, res


hist = []
SCFHIST = []
t0 = time.time()
for step in range(NSTEPS + 1):
    if step % 25 == 0 or step == NSTEPS:
        L, res = diag(False)
        hist.append(dict(step=step, loss=L, res=res, t=time.time() - t0, fallbacks=FB["n"]))
        print(f"step {step:4d} t {time.time() - t0:6.0f}s M2 loss {L:.4e} fb {FB['n']} | " + " ".join(
            f"{k}: Q {v['Q_ratio']:.3f} d {v['delta_model']:.2f}/{v['delta_dft']:.2f}" for k, v in sorted(res.items())), flush=True)
    if step == NSTEPS:
        break
    if SAVE_DIR and step in SAVE_STEPS:
        os.makedirs(SAVE_DIR, exist_ok=True)
        torch.save(model.state_dict(), os.path.join(SAVE_DIR, f"state_{KIND}_{SEED}_step{step:04d}.pt"))
    optimizer.zero_grad(set_to_none=True)
    SCFREC.clear(); fb0 = FB["n"]
    if LR_SCHED is not None:
        for _pg in optimizer.param_groups:
            _pg["lr"] = LR_SCHED[step]
    tb = train_batch(step)
    out = wrapper(model, tb.to_dict(), training=True)
    li = M1B.converge_constant_charge_m1b.last_info
    if SAVE_DIR and FB["n"] > fb0 and SAVED_FB[0] < int(os.environ.get("X15_SAVE_FB", "0")):
        os.makedirs(SAVE_DIR, exist_ok=True); SAVED_FB[0] += 1
        torch.save(model.state_dict(), os.path.join(SAVE_DIR, f"state_{KIND}_{SEED}_FAIL_step{step:04d}.pt"))   # the model that failed (pre-update)
    SCFHIST.append(dict(step=step, status=li.get("status"), steps=li.get("steps"), restarts=li.get("restarts"),
                        final_res_max=float(li["residual"].max()) if "residual" in li else None,
                        post_res=SCFREC.get("post_density_residual"), fallback=FB["n"] > fb0))
    M.STATE["training_step"] = True
    loss = m2(tb, out)
    M.STATE["training_step"] = False; M.RECORD.clear()
    loss.backward()
    if args.clip_grad is not None:
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.clip_grad)
    optimizer.step()

fin = hist[-1]["res"]
ok_d = all(abs(v["delta_model"] - v["delta_dft"]) <= 0.3 for v in fin.values())
ok_q = all(abs(v["Q_ratio"] - 1) <= 0.10 for v in fin.values())
spread = {c: (min(v["delta_model"] for k, v in fin.items() if k.startswith(c)), max(v["delta_model"] for k, v in fin.items() if k.startswith(c)))
          for c in ("LaFeAsO", "CaFeAsF")}
n_conv = sum(1 for r in SCFHIST if r["status"] == "converged")
rises = {c: next(v["delta_model"] for k, v in fin.items() if k == f"{c}_D15") - next(v["delta_model"] for k, v in fin.items() if k == f"{c}_D06")
         for c in ("LaFeAsO", "CaFeAsF")}
summary = dict(batch_mode=BATCH_MODE, lr_sched=os.environ.get("X15_LR_SCHED"), kind=KIND, seed=SEED, nsteps=NSTEPS, m1b=M1B_OVR, scf_converged_frac=n_conv / max(1, len(SCFHIST)),
               scf_steps_mean=float(np.mean([r["steps"] for r in SCFHIST])) if SCFHIST else None, delta_rise_D6_D15=rises, final_loss=hist[-1]["loss"], delta_within_0p3=ok_d, Q_within_10pct=ok_q,
               delta_range_model=spread, fallbacks=FB["n"], wall_s=time.time() - t0, update_config=str(args.fixedpoint_update_config))
print("SUMMARY", json.dumps(summary), flush=True)
json.dump(dict(summary=summary, history=hist, scf=SCFHIST), open(OUT, "w"), indent=1, default=str)
