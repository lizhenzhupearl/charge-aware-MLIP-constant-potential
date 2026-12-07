"""X15 R1b = R1 with ONE change: --fixedpoint_update_config OneBodyVariableUpdate + BiasedLinearPotentialEmbedding +
MLPNonLinearity (mace-scf's documented nonlinear option; R1 used the default NoNonLinearity). Writes r1_config.json
(file name kept so train_r1.py runs unchanged). Usage: python make_config_r1b.py <end0> <end1> [name] [out]
--- R1 docstring:
X15 R1: writes r1_config.json (argv for run_train.py). Usage: python make_config_r1.py <end0> <end1> [name] [out]
Identical to R0's make_config.py except: (1) heads info_keys add "x15_name" -> atoms.info["name"] (used ONLY to attach
the M2 label table m2_labels.json in x15_r1_m2._from_config_r1); (2) both stages add the M2 loss terms
layer_charge (W_Q) and layer_pair_moment (W_P), identical in s0 and s1 (weights fixed before training from scale
arguments; see EXPERIMENTS.md "X15 — R1 pre-registration").
Stress: not trained (user decision 2026-10-19, option (a)): FixedPoint cannot backprop stress in mace-scf 2955ca0,
so R0-R2 train energies + forces only; compute_stress False, no stress term in the loss. REF_stress stays in the xyz files."""
import json, sys
end0, end1 = int(sys.argv[1]), int(sys.argv[2]); name = sys.argv[3] if len(sys.argv) > 3 else "x15_r1b"
OUT = sys.argv[4] if len(sys.argv) > 4 else "r1_config.json"
W_Q, W_P = 1300.0, 210.0
man = json.load(open("data/split_manifest.json"))
E0 = {int(k): v for k, v in man["E0s"].items()}
heads = {"Default": {"info_keys": {"energy": "REF_energy", "stress": "REF_stress", "total_charge": "total_charge",
                                   "fermi_level": "fermi_level", "external_field": "external_field",
                                   "x15_name": "name"},
                     "arrays_keys": {"forces": "REF_forces", "molID": "molID"}}}
scf = {"num_scf_steps": 50, "scf_tolerance": 1e-6, "mixing_parameter": 0.1, "constant_charge": True,
       "initial_density": "local_guess", "initial_fermi_level": "from_data", "use_autograd_forces": True}
fpo = {"mode": "linearize_solve", "scf": scf}
sched = {0: {"name": "s0", "start": 0, "end": end0, "lr": 0.01,
             "loss": {"energy_per_atom": 1.0, "forces": 100.0, "layer_charge": W_Q, "layer_pair_moment": W_P}, "fixed_point_training_options": fpo},
         1: {"name": "s1", "start": end0 + 1, "end": end1, "lr": 0.001,
             "loss": {"energy_per_atom": 1000.0, "forces": 100.0, "layer_charge": W_Q, "layer_pair_moment": W_P}, "fixed_point_training_options": fpo}}
argv = ["--name", name, "--model", "FixedPoint", "--seed", "2026101902",
        "--train_file", "data/train.xyz", "--valid_file", "data/valid.xyz", "--test_file", "data/test.xyz",
        "--E0s", repr(E0), "--heads", repr(heads), "--train_schedule", repr(sched),
        "--error_table", "PerAtomRMSE",
        "--r_max", "5.0", "--num_interactions", "2", "--hidden_irreps", "64x0e+64x1o", "--max_ell", "2", "--correlation", "3",
        "--atomic_multipoles_max_l", "1", "--atomic_multipoles_smearing_width", "1.5", "--kspace_cutoff_factor", "1.5",
        "--electrostatic_pbc_method", "pbc", "--allow_low_density_pbc",
        "--field_feature_norms", "None", "--atom_density_scaling", "None", "--fermi_level_offset", "0.0",
        "--compute_stress", "False", "--optimizer", "adam", "--batch_size", "4", "--valid_batch_size", "8",
        "--ema", "--ema_decay", "0.99", "--patience", "40", "--eval_interval", "1",
        "--scheduler_patience", "15", "--lr_factor", "0.8",
        "--default_dtype", "float64", "--device", "cuda",
        "--log_dir", "logs", "--model_dir", "models", "--checkpoints_dir", "checkpoints", "--results_dir", "results",
        "--keep_checkpoints", "--save_cpu",
        "--fixedpoint_update_config", repr({"type": "OneBodyVariableUpdate", "potential_embedding_cls": "BiasedLinearPotentialEmbedding",
                                            "nonlinearity_cls": "MLPNonLinearity"})]
json.dump({"argv": argv, "schedule": sched, "m2_weights": {"layer_charge": W_Q, "layer_pair_moment": W_P}}, open(OUT, "w"), indent=1)
print(" ".join(argv[:6]), "... end0", end0, "end1", end1)
