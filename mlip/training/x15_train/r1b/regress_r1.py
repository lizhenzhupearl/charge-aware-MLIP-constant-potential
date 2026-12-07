"""X15 Part A regression: the trained R1 model (linear update) under M1 vs an M1b candidate (env X15_M1B, JSON).
All 360 training configs, fixed order, batches of 4 (as in training), through the training wrapper (linearize_solve,
forces on, training=False). Compares per batch: Anderson status / steps, fallbacks, and the outputs (energy, forces,
density, mu). Run in x15_train/r1b.  Usage: python regress_r1.py <out.json>
"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, "/path/to/repo/mlip/training/x15_tests")
sys.path.insert(0, HERE)
import numpy as np
import torch
import x15_patches as P
import x15_r1_m2 as M

M.apply_all_r1(os.path.join(HERE, "m2_labels.json"), 2026101902)
import x15_m1b as M1B
import mace.data
from mace import tools
from mace.tools import torch_geometric
import mace_scf.utils as msu
from mace_scf.utils.check_args import check_config_conflicts
from mace_scf.utils.load_data import load_train_valid_sets_from_xyz
from mace_scf.utils.model_training_wrappers import FixedPointWrapper

OVR = json.loads(os.environ.get("X15_M1B", "{}"))
FB = {"n": 0}
_orig_unroll = FixedPointWrapper._forward_unroll_scf


def _count(self, *a, **k):
    FB["n"] += 1
    return _orig_unroll(self, *a, **k)


FixedPointWrapper._forward_unroll_scf = _count
CFG = json.load(open(os.path.join(HERE, "r1_config.json")))
args = msu.extended_arg_parser().parse_args(CFG["argv"])
check_config_conflicts(args)
device = tools.init_device(args.device)
tools.set_default_dtype(args.default_dtype)
args.key_specification = mace.data.KeySpecification()
hd = next(iter(args.heads.values()))
args.key_specification.update(info_keys=hd.get("info_keys", {}), arrays_keys=hd.get("arrays_keys", {}))
train_set, _, _, _, _ = load_train_valid_sets_from_xyz(args, args.config_type_weights)
model = torch.load("/path/to/repo/mlip/training/x15_train/r1/models/x15_r1_s1.model", map_location=device, weights_only=False).double().to(device)
fpo = args.train_schedule[0]["fixed_point_training_options"]
OA = {"energy": True, "forces": True, "virials": False, "stress": False, "polarizability": False}
loader = torch_geometric.dataloader.DataLoader(dataset=train_set, batch_size=4, shuffle=False, drop_last=False)


def run(solver):
    if solver == "M1":
        P.apply_m1(); fn = P.converge_constant_charge_anderson
    else:
        M1B.apply_m1b(**OVR); fn = M1B.converge_constant_charge_m1b
    w = msu.make_model_wrapper(model=model, optimizer=None, output_args=OA, fixed_point_training_options=fpo)
    rows, outs = [], []
    for b in loader:
        b = b.to(device); fb0 = FB["n"]
        o = w(model, b.to_dict(), training=False)
        li = fn.last_info
        rows.append(dict(status=li["status"], steps=li["steps"], fallback=FB["n"] > fb0))
        outs.append({k: o[k].detach().cpu() for k in ("energy", "forces", "density_coefficients", "fermi_level")})
        for p in model.parameters():
            p.grad = None
    return rows, outs


r1, o1 = run("M1")
r2, o2 = run("M1b")
diff = {k: max(float((a[k] - b[k]).abs().max()) for a, b in zip(o1, o2)) for k in o1[0]}
same_status = sum(a["status"] == b["status"] for a, b in zip(r1, r2))
same_steps = sum(a["steps"] == b["steps"] for a, b in zip(r1, r2))
summ = lambda r: dict(converged=sum(x["status"] == "converged" for x in r), max_steps_reached=sum(x["status"] == "max_steps_reached" for x in r),
                      diverged=sum(x["status"] == "diverged" for x in r), fallbacks=sum(x["fallback"] for x in r),
                      steps_mean=float(np.mean([x["steps"] for x in r])), steps_max=int(max(x["steps"] for x in r)))
res = dict(m1b=OVR, n_batches=len(r1), M1=summ(r1), M1b=summ(r2), identical_status=same_status, identical_steps=same_steps, max_output_diff=diff)
print(json.dumps(res, indent=1), flush=True)
json.dump(res, open(sys.argv[1], "w"), indent=1)
