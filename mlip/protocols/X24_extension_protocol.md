# X24: one μ-MLIP for twelve layers; transfer to unseen pairings. Protocol DRAFT (2026-11-13)

Status: **APPROVED by the user 2026-11-13 ("批准"), including the proposals in §8** (read as: re-run the 3 start-up failures unchanged; drop Y2O2_Co2As2 scan D = 20/30; accept Co/Ni atoms; validation pairing now; E/F-only control 2 seeds; exclude the Bi2O2 q = -0.15 point). Hypotheses §7 fixed from here on.
Written after the DFT training data were generated (EXPERIMENTS "X24 … COMPLETE") and before any data check result was read into it except where marked.

## 1. Question and claim to be tested
- Question: does a single model, given energies and forces of eight layer pairings and the chemical-potential levels μ(q) of the twelve isolated layers, predict the charge transfer of fourteen pairings it has never seen, all of them dynamically stable compounds of the discovery paper?
- Paper statement if it passes: "each layer is labelled once; unseen pairings of the same layers follow without further data".
- One variable against the published μ-MLIP: the training set (two compounds → eight compounds, twelve layers). Architecture, loss, weights, schedule, K, r_max 7.5 Å, σ 1.5 Å unchanged.

## 2. Layers and split (proposed 2026-11-12, confirmed by the user except where noted)
- Cations (5): La2O2, Ca2F2 (existing), Bi2O2, Pb2F2, Y2O2. Anions (7): Fe2As2 (existing), Ni2As2, Pd2As2, Co2As2, Cr2As2, Cr2Si2, Fe2Bi2.
- **Train (8 pairings):** LaFeAsO, CaFeAsF (existing data) + Bi2O2|Cr2As2, Bi2O2|Fe2Bi2, Pb2F2|Ni2As2, Pb2F2|Cr2Si2, Y2O2|Co2As2, La2O2|Pd2As2. Each new layer occurs in exactly one training pairing (user, 2026-11-12).
- **Validation (1):** Pb2F2|Co2As2 (scheduler and EMA selection only; no DFT exists yet: 3 stacks + isolated layers, see §6).
- **Test (14), never trained on:** Bi2O2 × {Fe2As2, Cr2Si2, Co2As2, Ni2As2}; Pb2F2 × {Fe2Bi2, Cr2As2, Fe2As2, Pd2As2}; Y2O2 × {Cr2As2, Fe2Bi2, Ni2As2, Fe2As2, Cr2Si2}; La2O2|Cr2Si2.
- Flagged in advance as hard cases (small driving force, X23 values): Y2O2|Fe2Bi2 (Δμ ≈ −0.03 eV), Y2O2|Pd2As2 (0.43 eV, not in the test set).

## 3. Data
- New: `dft/X24_extension/` (1460 single points; 1453 converged). Existing pnictide data unchanged.
- Per new compound, as for LaFeAsO/CaFeAsF: train/valid/test 80/10/10 split of the D ≤ 15 Å pool (bulk, sep, scan D ≤ 15), seeded; D = 12 Å kept out of training as before; scan and ref at D ≥ 18 Å are evaluation only.
- Excluded data (decision needed, §8): 3 start-up failures, Y2O2_Co2As2 scan D = 20 (not converged) and D = 30 (wall time).
- E0s: isolated atoms of the 8 new elements (Co and Ni slightly unconverged, §8).
- Level labels: μ(q) = E_F − V_vac of the 12 new isolated layers (6 per compound) at q = −0.15, −0.05, 0, +0.05, +0.30 e per cell; q = +0.15 held out; q = −0.30 computed, excluded if electrons leave the layer (check C4). Same definition as `b2_labels.json`.

## 4. Code changes needed before any run (none made yet)
1. Converter for X24 into the xyz format of `mlip/x15_train/data` with the same keys; merged train/valid/test files; split manifest.
2. **Layer assignment by atom index, not by element.** The existing code assigns layers by element sets (CAT = {La, Ca, O, F}). Bi2O2_Fe2Bi2 has Bi in both layers. Convention fixed in the X24 inputs: atoms 1–8 cation layer, 9–16 anion layer. Every place that uses CAT (trainer, evaluation, planar Q, label graphs) must read the layer index from the data instead.
3. Label file: `b2_labels.json` extended with the 12 new layers (same fields: E, E_F, W_label, F_centre, zc, c, A).
4. Config: r1_config with the new xyz paths and E0s for 14 elements; avg_num_neighbors recomputed (new data).
5. Evaluation: compound lists and DFT reference values (QIND, DIND, Δμ) read from the X24 analysis files instead of the hard-coded dictionaries in x17_eval.py.
- Checks: (c1) the converter reproduces the existing LaFeAsO/CaFeAsF xyz files bit for bit when run on the old data; (c2) with only the old compounds the new code reproduces a 50-step smoke test of the published model to all printed digits; (c3) layer indices of every new graph checked against the POSCAR order; (c4) 50-step smoke test on the full set (time per step).

## 5. Runs
- 2 seeds (2026101902, 2026102401), μ-MLIP (mode "wonly"), one GPU each on the GPU server.
- Schedule as published (231 + 100 epochs). With ≈ 4× the data an epoch takes ≈ 4× longer: estimate 4–6 h per run → overnight runs (start after 16:00, done before 10:00).
- Control (same data, no level labels): E/F only, 2 seeds. Needed for the statement that the levels, not the larger data set, fix the transfer.

## 6. DFT still needed for the test (after training, after the predictions are written)
- Validation pairing Pb2F2|Co2As2 and the 14 test pairings: each compound's own relaxed √2×√2 cell (P1/P2 tight_relax), layers pulled apart as in the training data, D = 6, 10, 15 Å; stack + 2 isolated layers per D → 9 single points per pairing, 135 in all; reference Q from planar Δρ, Δμ from the isolated layers.
- Cost from X24 timings (≈ 13 min per single point averaged over the slow cases): ≈ 30 node-hours ≈ 1000 core-hours.

## 7. Hypotheses (to be fixed before training; proposed)
- **H-X1 (fit):** test E MAE ≤ 2 meV/atom and F MAE ≤ 50 meV/Å, per compound; the two published compounds not worse than the published model by more than 0.5 meV/atom.
- **H-X2 (training pairings, held-out gaps D ≥ 18):** Q/Q_DFT within ±10 % and Δμ within ±5 % for every training pairing.
- **H-X3 (levels):** held-out μ(q = +0.15) within 50 meV for every new layer.
- **H-X4 (transfer, the claim):** in all 14 test pairings with Δμ_DFT ≥ 0.5 eV the direction is right, and at D ≥ 10 Å Q/Q_DFT lies within ±20 % in at least 80 % of them (window of the existing unseen-combination test). Y2O2|Fe2Bi2 reported separately.
- **H-X5 (control):** E/F-only models fail H-X4 (wrong direction or outside ±20 % in more than 20 % of the pairings).
- Reported without pass/fail: Q at D = 6, interlayer dipole, E_int, error against lattice mismatch between the test compound and the parent of each layer.

## 7b. Data-check result (2026-11-13, read before this section was written)
- Capacitor identity holds in all six new compounds (0.97–1.08 at D = 6 Å, 0.99–1.02 at D ≥ 15 Å); direction as predicted; Δμ_iso 0.83–2.03 eV.
- Labels clean except one point: Bi2O2 layer of Bi2O2_Fe2Bi2 at q = −0.15 fails the Janak check (−157 meV); proposed to exclude it by the existing rule (Janak deviation > 20 meV), as q = −0.30 is excluded everywhere.

## 8. Decisions for the user
1. Approve the protocol (or change it).
2. Failed DFT runs: re-run the 3 start-up failures unchanged? Y2O2_Co2As2 scan D = 20/30: drop, or re-run with different charge mixing (a settings change for two points)?
3. Accept the Co and Ni atom energies (last SCF change 4e-6 and 4e-4 eV)?
4. Validation pairing: compute Pb2F2|Co2As2 now (before training; ≈ 9 single points)?
5. E/F-only control: 2 seeds, as proposed?
6. Exclude the single label point Bi2O2 (from Bi2O2_Fe2Bi2), q = −0.15 (Janak −157 meV)?

## 9. Decision rule
- H-X1–H-X4 pass: KEEP; the transfer test becomes the application part of the paper (Fig. 3, merged with the existing unseen combinations).
- H-X4 fails with H-X1–H-X3 passing: round 2 (each new layer in a second training pairing, user's rule of 2026-11-12), reported as a second round.
- H-X1 or H-X2 fails: the model does not absorb the larger chemistry at this size; reported as is, no retuning before the user decides.
