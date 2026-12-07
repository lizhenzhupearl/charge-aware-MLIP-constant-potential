# Step 3: full training of the variational multipole model (X17-2) with thermodynamic-pair labels. Protocol (DRAFT, 2026-10-24)

Status: draft for user review. Nothing is run until approved. MLIP training needs sign-off (memory: mlip-finetune-supervision).

## 1. Question
With full E/F data, does supervising the conjugate pair (Q, Δμ) plus each layer's charged-state level W(q) give one model that gets all of these right at once?
- The structure (E/F).
- The charge transfer (Q).
- The driving force (Δμ).
- The short- and long-range interaction energy (E_int).

And does E/F-only training (the TCCP-MLP recipe) fail in this closed internal-transfer regime?

## 2. Model and data (unchanged from the X15/X17 line)
- **Model:** X17-2 (variational multipole QEq on the R1 MACE backbone; x17_model.py; unit tests T1–T6 pass).
- **Data:** R1 split, 360 train / 50 valid / 48 test (+ 24 test_extrap stacks D18–30, evaluation only). E0s and key specification as R1.
- **Label sets:**
  - **B1:** the 8 labelled stacks (D 6/8/10/15 × 2 compounds) with relative layer charge, plus Δμ_s on the two D15 stacks (slope of E(Q); DFT Δμ_iso 1.589 / 1.255).
  - **B2:** charged isolated layers at D30 geometry, W(q) = E_F − V_LOCPOT(z_vac) with the uniform-background convention shared with the model.
    - Trained: q ∈ {−0.15, −0.05, 0, +0.05, +0.30}. q = −0.30 is excluded: the added electrons spill into the vacuum well of the background (EXPERIMENTS B2 result).
    - Held out: q = +0.15 (D30 cell) and La4O4 q = ±0.15 in the D15 cell.

## 3. Training recipe (x17_step3.py; smoke-tested)
- **Schedule:** R1 schedule.
  - s0: 231 epochs, lr 0.01, E/atom 1 + F 100.
  - s1: 100 epochs, lr 0.001, E/atom 1000 + F 100.
  - Adam amsgrad, ReduceLROnPlateau 0.8/15, EMA 0.99 (evaluated), clip 10, batch 4.
- **Regular steps:** E/F on all 360 configs, each once per epoch, so labelled configs are not over-weighted. This removes the R1-allD confound.
- **Label step:** every K = 18 regular steps (5× per epoch), one optimiser step on labels only, with weight w_lab = 100 on relative errors.
- **Cost:** ≈ 0.15 s/step, ≈ 1.5–2 h per run on one L40S.

## 4. Runs (one variable per comparison)

| run | labels | seed | compares to |
|---|---|---|---|
| S3-full-s1 | B1 + B2 | 2026101902 | — |
| S3-full-s2 | B1 + B2 | 2026102401 | seed spread |
| S3-B1-s1 | B1 only | 2026101902 | S3-full-s1: effect of B2 |
| S3-efonly-s1 | none (E/F only) | 2026101902 | S3-full-s1: effect of all labels; tests the TCCP E/F-only claim in the closed regime |

GPUs 5–7 on the GPU server (4 runs, one GPU shared). ≈ 8 GPU-h in total.

## 5. Oracles (pre-registered; X15 definitions kept for the comparison table)
- **O7:** test E MAE ≤ 2 meV/atom and F MAE ≤ 50 meV/Å.
  - For reference: R0 1.77 / 10.0, R1 2.78 / 11.9, R1-allD 4.54 / 31.
- **O1:** Q/Q_ind within ±10 % at D18–30 (unlabelled). Also reported: ±5 % at all D.
- **O2:** Δμ_iso (vacuum route) within ±15 %. Also reported: ±5 %.
- **O3:** E_int within ±10 % for g ≥ 9 Å (D ≥ 12).
- **O3s (new):** E_int within ±20 % at D6–10 (short range).
- **O4:** δ within ±0.5 Å at the unlabelled D12–30. Also reported: D6–12 within ±0.3 Å.
- **OW (new):** held-out W within 50 meV of DFT: q = +0.15 for each layer (D30 cell), plus La4O4 q = ±0.15 in the D15 cell.
- **Reported, not pass/fail:**
  - Step A audit (site share of the curvature; δ_es);
  - dW/dq per layer vs DFT;
  - the D15-cell W points (vacuum-size check).

## 6. Hypotheses and decision rules
- **H3-1:** S3-full passes O7, O1, O2, O3 and O3s (both seeds).
  - If yes → the label SOP (E/F + Q + μ/W) is sufficient. This is the core claim for the PRL.
- **H3-2:** S3-efonly fails O1 or O2 (wrong-sign or wrong-magnitude Q or Δμ, as R0) while passing O7.
  - If yes → E/F-only is insufficient for internal charge transfer (contrast with TCCP-MLP's open-electrode result).
- **H3-3:** S3-full has a smaller site share of the curvature than S3-B1 (Step A audit), i.e. B2 pins the es/site split.
  - If not → W(q) labels do not constrain the split at this weight; report.
- **If O7 fails in S3-full but passes in S3-efonly:** the labels cost energy accuracy (as R1). Next would be a single weight scan on w_lab, pre-registered separately.

## 7. B2 DFT checks that gate the use of B2 labels (RESULTS 2026-10-24: all pass after excluding q = −0.30)
- (i) Janak: dE/dq vs E_F within 20 meV.
- (ii) The intrinsic Fermi shift X(q) = [E_F(q) − V(q)(z_c)] − [E_F(0) − V(0)(z_c)] (V = LOCPOT at the layer centre z_c) at q = ±0.15 agrees within 30 meV between the D15 and D30 cells.
  - Amended 2026-10-24 before any analysis: raw W of a charged slab depends on cell size by construction, and no unique "corrected vacuum level" exists. X(q) is the cell-independent quantity.
  - The training labels stay raw W in the same cell as the model, so the convention is shared.
- (iii) W_cat(0) − W_an(0) reproduces X4 Δμ_iso within 20 meV.

If any check fails, the B2 label set is not used, and S3-full = S3-B1. The table then drops one row.

**Results:**
- (iii) 1.588 / 1.255 vs 1.589 / 1.255 eV.
- (ii) 1–2 meV.
- (i) trapezoid 0–2 meV, except the −0.30 interval, which is excluded (vacuum spill-out).
- B2 labels are usable.

## 8. Planned: transfer test of the W(q) labels (added 2026-10-25; user "好的，把迁移检验列进计划", i.e. "OK, add the transfer test to the plan"; NOT yet run, needs sign-off)
**Question:** do per-layer W(q) labels make the charge-transfer physics transferable to a layer pair whose Q and Δμ were never labelled? Within the trained compounds W(q) mainly improves the internal es/site split (site share 47–49 % → 22–35 %), while Q and Δμ were right with or without it.

**Stage T-A (no new DFT): leave-one-pair-out.**
- Train with E/F for all configurations (Ca stacks included) and stack labels Q(D) and Δμ_s for **LaFeAsO only**. Predict the CaFeAsF stacks: Q(D), Δμ, E_int.
- Arms (one variable: the W set):
  - A1: W(q) for all four layers;
  - A2: no W;
  - A3: W(q) for the La layers only. This separates "the target layers' own W" from "W in general".
- Recipe: Step 3c (r_max 7.5, K 18, w_lab 100); 2 seeds per arm; ≈ 6 × 3 h.
- Oracles on CaFeAsF (unlabelled):
  - Q/Q_DFT within ±10 % at D18–30;
  - Δμ within ±5 %;
  - E_int within ±10 % at D ≥ 15;
  - site share at D6.
- **Hypothesis H-T1:** A1 meets the Ca oracles; A2 does not (Δμ or Q off, compensated by site capacitance); A3 lies in between.
- **If A2 transfers as well as A1:** W(q) is not needed for transfer within this family. Report it, and keep W only as the physical-consistency label.

**Stage T-B (new DFT, later, separate decision): a genuinely new combination.**
- Example: an La2O2|Ca2F2 cation–cation stack. Predicted from the B2 levels: Δμ ≈ W_cat(La) − W_cat(Ca) ≈ 0.16 eV (small transfer, a sharp test). Alternatively a polar superlattice [La2O2][Fe2As2][Ca2F2][Fe2As2].
- Lattice mismatch (a ≈ 4.03 vs 3.88 Å, ≈ 4 %) must be handled. Note: the stacking line of Paper B was dropped on 2026-10-24; T-B would be MLIP validation only.
- DFT stacks at 3–4 D on the HPC cluster.
