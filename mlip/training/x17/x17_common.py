"""X17 shared setup: data, labels and model build exactly as the X15 fit test (r1b/fit_test_r1b2.py), with
--model MACEQEq for the backbone, wrapped by x17_model.X17. Run from mlip/x17 (data -> ../x15_train/r1b/data)."""
import ast, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
R1B = "/path/to/repo/mlip/training/x15_train/r1b"
# C2 port (2026-10-28): X17_CFG / X17_LABELS / X17_NFIT select another system; defaults = pnictide R1 (unchanged)
CFG_PATH = os.environ.get("X17_CFG", os.path.join(R1B, "r1_config.json"))
LAB_PATH = os.environ.get("X17_LABELS", os.path.join(R1B, "m2_labels.json"))
NFIT = int(os.environ.get("X17_NFIT", "24"))
sys.path.insert(0, "/path/to/repo/mlip/training/x15_tests"); sys.path.insert(0, R1B); sys.path.insert(0, HERE)
import torch
import x15_r1_m2 as M
M.apply_all_r1(LAB_PATH, 2026101902)       # data patch + M2 losses (+ M1, unused here)
import mace.data
import mace.modules as MM
from mace import tools
from mace.tools import torch_geometric
import mace_scf.utils as msu
import mace_scf.utils.run_train_utils as RTU
from mace_scf.utils.load_data import load_train_valid_sets_from_xyz
from mace_scf.utils.check_args import check_config_conflicts
from mace_scf.electrostatics.loss import _LOSS_FUNCTIONS
from x17_model import X17
from x17_3_model import X17_3


def build(seed=2026101902, dipoles=True, order=2, r_max=None):
    CFG = json.load(open(CFG_PATH))
    argv = list(CFG["argv"])
    argv[argv.index("--seed") + 1] = str(seed)
    argv[argv.index("--model") + 1] = "MACEQEq"
    if r_max is None and os.environ.get("X17_RMAX"):         # eval scripts: avg_num_neighbors is fixed at build time
        r_max = float(os.environ["X17_RMAX"])
    if r_max is not None:                                  # Step 3 cutoff test (EXPERIMENTS "r_max 7.5")
        argv[argv.index("--r_max") + 1] = str(r_max)
    if os.environ.get("X17_SIGMA"):                       # X26: width of the Gaussian multipoles (default from the config: 1.5 A)
        argv[argv.index("--atomic_multipoles_smearing_width") + 1] = os.environ["X17_SIGMA"]
    if os.environ.get("X17_KFAC"):                        # X26: keep the truncation of the reciprocal sum when sigma changes
        argv[argv.index("--kspace_cutoff_factor") + 1] = os.environ["X17_KFAC"]
    i = argv.index("--train_schedule") + 1                 # FixedPoint-only SCF options are not valid for MACEQEq
    sched = ast.literal_eval(argv[i])
    for st in sched.values():
        st.pop("fixed_point_training_options", None)
    argv[i] = repr(sched)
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
        args.avg_num_neighbors = MM.compute_avg_num_neighbors(train_loader)
    atomic_charges = RTU.get_formal_charges(args.model, args.formal_charges_from_data, args.atomic_formal_charges, z_table)
    qeq = RTU.build_model(args=args, z_table=z_table, atomic_energies=atomic_energies, atomic_charges=atomic_charges,
                          train_loader=train_loader)
    if order == 2:
        model = X17(qeq, args.hidden_irreps, dipoles=dipoles).to(device)
    else:                                                  # order 3, or "3off" (X17_3 class with the cubic terms off)
        model = X17_3(qeq, args.hidden_irreps, third_order=(order == 3), dipoles=dipoles).to(device)
    return args, device, model, train_set, valid_set


def fit_batch(train_set, device):
    fit = [d for d in train_set if int(round(float(d.m2_role))) in (1, 2, 3)]
    assert len(fit) == NFIT, (len(fit), NFIT)
    return fit, next(iter(torch_geometric.dataloader.DataLoader(dataset=fit, batch_size=24, shuffle=False))).to(device)


def m2_loss(bd, out):
    return 1300.0 * _LOSS_FUNCTIONS["layer_charge"](bd, out) + 210.0 * _LOSS_FUNCTIONS["layer_pair_moment"](bd, out)
