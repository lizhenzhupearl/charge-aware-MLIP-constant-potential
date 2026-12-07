"""X15 pre-training tests: shared helpers (model build, batch build, SCF evaluation).

No training happens here. Models are randomly initialised through mace-scf's own
`mace_scf.utils.run_train_utils.build_model` (FixedPoint branch), fed with an argparse
Namespace produced by mace-scf's own `extended_arg_parser` and its config fill-in helpers
(the same calls `scripts/run_train.py` makes, minus data-file handling).
"""
import ast
import os

import numpy as np
import torch
from ase.io import read

import mace.data
import mace.modules
from mace.tools import AtomicNumberTable, torch_geometric

import mace_scf.data
import mace_scf.utils as msu
from mace_scf.utils import check_args as CA
from mace_scf.utils.run_train_utils import build_model
from mace_scf.electrostatics.fixed_point_options import validate_fixed_point_scf_options, FIXED_POINT_SCF_DEFAULTS

HERE = os.path.dirname(os.path.abspath(__file__))
POSCAR = os.path.join(HERE, "POSCAR_LaFeAsO_D15")
Z_TABLE = AtomicNumberTable([8, 26, 33, 57])  # O Fe As La
CATION_LAYER = ("La", "O")   # molID 0
ANION_LAYER = ("Fe", "As")   # molID 1

HEADS = {"Default": {
    "info_keys": {"total_charge": "total_charge", "fermi_level": "fermi_level",
                  "external_field": "external_field",
                  "layer_charge_ref": "layer_charge_ref", "layer_moment_ref": "layer_moment_ref"},
    "arrays_keys": {"molID": "molID"},
}}


def load_atoms(path=POSCAR, with_molid=True):
    atoms = read(path)
    atoms.info["total_charge"] = 0.0
    atoms.info["fermi_level"] = 0.0
    atoms.info["external_field"] = np.zeros(3)
    if with_molid:
        sym = np.array(atoms.get_chemical_symbols())
        atoms.arrays["molID"] = np.where(np.isin(sym, CATION_LAYER), 0, 1).astype(int)
    return atoms


def keyspec(heads=HEADS):
    ks = mace.data.KeySpecification()
    h = heads["Default"]
    ks.update(info_keys=dict(h["info_keys"]), arrays_keys=dict(h["arrays_keys"]))
    return ks


def make_batch(atoms_list, r_max=5.0, max_l=1, heads=HEADS):
    ks = keyspec(heads)
    data = [mace_scf.data.ExtAtomicData.from_config(
        mace.data.config_from_atoms(a, key_specification=ks), z_table=Z_TABLE, cutoff=r_max,
        atomic_multipoles_max_l=max_l, heads=["Default"]) for a in atoms_list]
    loader = torch_geometric.dataloader.DataLoader(dataset=data, batch_size=len(data), shuffle=False, drop_last=False)
    return next(iter(loader)), loader


def make_args(extra=(), fill=True):
    """Namespace from mace-scf's own parser, small model of the approved protocol (§3, §13)."""
    sched = "{0: {'start': 0, 'end': 0, 'name': 's0', 'loss': {'energy_per_atom': 1.0}}}"
    argv = ["--name", "x15_test", "--model", "FixedPoint", "--train_schedule", sched,
            "--heads", repr(HEADS), "--error_table", "PerAtomRMSE",
            "--r_max", "5.0", "--num_interactions", "2", "--hidden_irreps", "64x0e+64x1o",
            "--max_ell", "2", "--correlation", "3",
            "--atomic_multipoles_max_l", "1", "--atomic_multipoles_smearing_width", "1.5",
            "--field_feature_norms", "None", "--atom_density_scaling", "None",
            "--fermi_level_offset", "0.0", "--default_dtype", "float64", "--device", "cpu"] + list(extra)
    args = msu.extended_arg_parser().parse_args(argv)
    if not fill:
        return args
    # the subset of check_config_conflicts that does not need train/valid files
    CA.check_and_fix_train_schedule(args)
    CA.compute_and_fill_irreps(args)
    CA.fill_fixedpoint_update_config(args)
    CA.fill_field_readout_config(args)
    if args.field_feature_max_l is None:
        args.field_feature_max_l = args.atomic_multipoles_max_l
    return args


def build_random_model(seed=0, loader=None):
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(seed)
    np.random.seed(seed)
    args = make_args()
    if loader is None:
        _, loader = make_batch([load_atoms()])
    args.avg_num_neighbors = float(mace.modules.compute_avg_num_neighbors(loader))
    args.field_feature_norms = msu.run_train_utils.get_field_feature_norms(loader, args, "cpu")
    args.atom_density_scaling = msu.run_train_utils.get_atom_density_scaling(loader, args, "cpu", z_table=Z_TABLE)
    atomic_energies = np.zeros(len(Z_TABLE))
    model = build_model(args, Z_TABLE, atomic_energies, None, loader)
    model.eval()
    return model.double(), args


def scale_field_response(model, factor):
    """Multiply the weights of the potential -> feature tensor product inside the field-dependent
    update block (OneBodyVariableUpdate.potential_embedding.prod). The update is affine in the
    field features (NoNonLinearity), so this multiplies d(field-dependent multipoles)/d(field features)
    -- including the response to the Fermi level, which enters through the same features -- by
    `factor`, while leaving the field-independent offset (node_feats_linear) untouched."""
    with torch.no_grad():
        for p in model.field_dependent_charges_map.potential_embedding.prod.parameters():
            p.mul_(factor)


def scf_options(**kw):
    return validate_fixed_point_scf_options(kw, FIXED_POINT_SCF_DEFAULTS)


def batch_dict(batch):
    d = batch.to_dict()
    return d


def fixed_point_residual(model, d, local_state, density, fermi):
    """Solver-independent check: max|p - (q0 + field_dep(p, mu))| and |Q - Q0| using the same
    map definition as mace-scf's linearize_solve / implicit modules (graph-wise Fermi features)."""
    with torch.no_grad():
        ff = model.features_from_fermi_level(d["batch"], local_state.positions, fermi)
        fd, _ = model.scf_step(d, local_state, density, density, ff)
        out = local_state.field_independent_charge_density + fd
        r = (density - out).abs().max().item()
        n_g = d["ptr"].numel() - 1
        Q = torch.zeros(n_g, dtype=density.dtype).index_add_(0, d["batch"], density[:, 0])
        dq = (Q - d["total_charge"]).abs().max().item()
    return r, dq


def map_jacobian_spectrum(model, d, local_state, density, fermi):
    """Eigenvalues of J = dF/dp (multipole map at fixed mu) at the given state, dense, for diagnosis."""
    p0 = density.detach().clone().reshape(-1).requires_grad_(True)

    def F(pflat):
        p = pflat.reshape(density.shape)
        ff = model.features_from_fermi_level(d["batch"], local_state.positions, fermi.detach())
        fd, _ = model.scf_step(d, local_state, p, p, ff)
        return (local_state.field_independent_charge_density.detach() + fd).reshape(-1)

    J = torch.autograd.functional.jacobian(F, p0)
    ev = torch.linalg.eigvals(J.detach())
    return ev
