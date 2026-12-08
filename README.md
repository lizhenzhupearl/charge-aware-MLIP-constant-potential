# Chemical-potential supervision of charge transfer in MLIPs (μ-MLIP)

Code and small data for the manuscript *Thermodynamic-Pair Supervision of Charge Transfer in Machine-Learning Potentials* (in preparation).

A MACE backbone predicts, for every atom, a local energy and response parameters (electronegativity χ, hardness η, local field **e**, polarisability α).
Charges and dipoles follow from a variational solve at fixed total charge. The Lagrange multiplier λ of that solve gives the chemical potential, μ = φ_vac − λ.
The long-range energy is the periodic Ewald sum of Gaussian multipoles with σ = 1.5 Å, with the G = 0 term dropped.
The μ-MLIP is trained on energies and forces, plus the vacuum-referenced chemical-potential levels μ(q) of the isolated charged subsystems.

This repository is a curated snapshot of a research code base. Script names follow the internal experiment labels (X15, X17, …).

## Layout

| Path | Content |
|---|---|
| `mlip/training/x17/` | Model and training. `x17_model.py`: multipole charge-equilibration model. `x17_common.py`: data, labels, model build. `x17_step3*.py`: training variants. `x17_eval.py`: evaluation, plus the audits and tests used in the paper. |
| `mlip/training/x15_tests/`, `mlip/training/x15_train/r1b/` | Runtime patches for MACE-SCF (`x15_patches.py`; no mace-scf source file is edited), layer-loss helpers (`x15_r1_m2.py`), configuration (`r1_config.json`), and the pnictide training data (`data/train,valid,test.xyz`). |
| `mlip/training/x17c2/data/` | Al\|Pt training data and labels. |
| `mlip/training/x18/` | MACE-LES comparison: training launcher and evaluation. |
| `mlip/training/x24/` | Twelve-layer transfer test (training on new pairings, evaluation on unseen ones). |
| `mlip/X17_tests/`, `mlip/x24_code/` | Analysis copies of the scripts, plus evaluation results (`result.json`, `wq_*.json`, `planar_eval/`, frozen predictions) read by the figure and table scripts. |
| `mlip/protocols/` | Pre-registered protocols referenced in the script docstrings as `mlip/X*_protocol.md`. |
| `dft/` | DFT label generation and analysis: charged isolated layers `B2_charged_layers` with labels `b2_labels.json`; Al\|Pt `C2_AlPt`; training data `X15_data`; Hirshfeld charges `X18_hirshfeld`; unseen pairs `X21_unseen_pairs`; layer levels `X23_layer_levels`; twelve-layer extension `X24_extension`; small gaps `X25_small_gap`. Inputs, PBS scripts, analysis scripts and the extracted JSON/CSV are included. |
| `manuscripts/.../figs/`, `manuscripts/.../make_si_*.py` | Figure scripts: `make_fig1_v10.py` (Fig. 1), `make_prl_figs_v7.py` (Fig. 2), `make_fig3_v8.py` (Fig. 3). SI table generators. They use paths relative to the repository root. |

## Models in the paper

| Model | Script | Mode |
|---|---|---|
| E/F-only | `x17_step3.py` (pnictides), `x17c2_step3.py` (Al\|Pt) | `--mode efonly` |
| q-MLIP (Hirshfeld atomic charges) | `x17_step3q.py` (+ `x18_make_qlab.py`, `dft/X18_hirshfeld/collected/hirshfeld_all.json`) | `--mode qlab` |
| μ-MLIP (levels only) | `x17_step3w.py`, `x17c2_step3w.py`, `x24/x24_step3w.py` | `--mode wonly` with `--b2 <labels>` |
| Pair-labelled control | `x17_step3.py`, `x17c2_step3.py` | `--mode full` |
| Planar-Q label (negative result, SI) | `x17_step3p.py`, `x17_step3x.py` | — |
| MACE-LES comparison | `x18/x18_run.sh`, `x18/x18_les_eval.py` | — |

Label μ(q) = E_F − V_vac at q = −0.15, −0.05, 0, +0.05, +0.30 e per cell, computed in the same cell and with the same G = 0 convention as the model (see the SI, Sec. S1). One label step is taken after every 18 E/F steps.

## Environment

See `ENVIRONMENT.md`.

## Not included

- VASP outputs (OUTCAR, CHGCAR, LOCPOT, …).
- POTCAR files: the VASP licence does not allow redistribution.
- Trained model checkpoints.
- The full DFT database of the separate materials study.

## Caveats

- Machine-specific paths and allocation details have been replaced by placeholders (`/path/to/repo`, `/path/to/envs`, `$HOME`, `#PBS -P <PROJECT_ID>`). Adjust them, and the PBS resource requests, before running.
- The training scripts expect to be run from their own directory. The pnictide scripts read data through `x17/data -> ../x15_train/r1b/data`; recreate that link with `ln -s ../x15_train/r1b/data mlip/training/x17/data`.

## License

MIT; see `LICENSE`.
