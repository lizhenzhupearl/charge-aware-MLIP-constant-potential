# Environment

The model environment was used for all models except LES:

- Python 3.11
- torch 2.5.1+cu121
- e3nn 0.4.4
- mace-torch 0.3.14
- mace_scf 0.4.4, installed editable from https://github.com/ACEsuit/mace-scf at commit `2955ca0ea1e2c02e7a63fd314f05f5dd46097d34`, without source modifications. Our changes are applied at runtime by `mlip/training/x15_tests/x15_patches.py`.
- graph_longrange 0.4.4, which provides the Gaussian-multipole Ewald sum `GTOElectrostaticEnergy`.

The LES comparison (`mlip/training/x18/`) uses a separate environment with the published LES library and its MACE interface (`mace_run_train --model MACELES`).

DFT: VASP with PBE and PAW. Settings are given in the SI and in the input generators under `dft/`.
