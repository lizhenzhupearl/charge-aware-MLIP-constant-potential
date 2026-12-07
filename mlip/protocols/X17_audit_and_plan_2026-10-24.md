# X15/X17 training audit and next-step plan (2026-10-24)

User request (2026-10-24): "关于训练，你再做一次仔细的审核的分析，然后给出下一步的方案" (i.e. "on the training, do another careful audit and analysis, then propose the next steps"). The stacking path was dropped the same day.

## 1. What is established (with the evidence that carries it)
| claim | evidence | strength |
|---|---|---|
| E/F labels alone do not fix the charge physics | R0: wrong-sign Q, Δμ (EXPERIMENTS R0) | strong |
| Layer-charge/moment labels (M2) fix the sign | R1: O1 1.12–1.23 | strong |
| One labelled D per batch blocks δ(D) | (a1)/(a2) single-variable controls, bit-identical init | strong (one seed) |
| All-D batches give δ(D) + O1/O4 in full training | R1-allD | medium: one seed, labelled configs over-weighted ~84× (pre-registered confound) |
| A non-variational charge model can have right charges and wrong long-range energies | R1-allD E_int decomposition: Coulomb part physical, learned electron term extrapolates freely beyond D15 | strong for this model; mechanism = extrapolation (three specific mechanisms tested and rejected) |
| A variational model predicts long-range E_int from its charges | X17 fit test: D18–30 never trained, Ca 3–5 %, La 12–19 %; Δμ within 15 % without calibration | medium: one fit test, not converged in energy |

## 2. Audit findings (new today)
1. **δ saturation in X17 is a property of the second-order functional, not of convergence. Shown numerically.**
   - The induced multipole pattern per unit transferred charge, (x_stack − x_iso)/Q, is identical for all D ≥ 15 (max deviation < 1e-4 e and e·Å per e; `x17/x17_shape.py`). Deviations at D 6–12 decay exponentially (near field of the discrete charges inside the cutoff).
   - Reason: beyond r_cut every layer's χ, η, e, α equal the isolated values. A quadratic functional gives a linear response, and both drives (the charge-transfer potential and the capacitor field) scale with Q. So the induced shape, and δ = first moment / Q, are Q-independent.
   - DFT δ still changes between D12 and D30 (La 3.65 → 4.07 Å) with no orbital overlap left. That is a non-linear (Q-dependent) response, consistent with Paper A's non-linear cation-side δ(Q).
   - **Consequence:** reading (i) "not converged" cannot explain the large-D saturation; a longer fit of the same model is not the decisive next test. Reading (ii) is confirmed.
2. **The energy fit plateaus, it is not converging.** E/atom RMS falls 4.5 eV → 25 meV in 100 steps, then oscillates between 20 and 31 meV for 1400 steps (constant lr 0.01, no schedule, no EMA, M2 weights 1300/210 next to E 1000). At 25 meV/atom ≈ 400 meV per 16-atom cell, the short-range E_int (D6: 956 meV) cannot be resolved. So the short-range E_int failure of the fit test is a recipe issue (LR, weights, data = 24 graphs), not physics.
3. **The R1-allD over-weighting confound is still unresolved.** Labelled configs appear in every batch; this probably drives its O7 failure (4.5 vs 2.8 meV/atom). Not yet separated.
4. **Single seeds.** R1, R1-allD and X17 each have one seed. Step 1b showed strong seed dependence of the optimisation. Any claim for Paper C needs ≥ 2 seeds.
5. **Tests to repeat on trained models:** the X17 force-vs-FD test T3 was done at init, where forces were tiny. It must be repeated on the trained model.
6. **Upstream bug (not ours):** MACEQEq passes [N,1] charges to an l=1 Coulomb module and mis-evaluates E_Coul. X17 is not affected (it passes [N,4]). Anyone using stock MACEQEq with atomic_multipoles_max_l 1 is affected. To report.
7. **Checked and fine:**
   - X17 multipole layout and dipole convention are identical to MACE-SCF (same Coulomb module, e3nn order; M2/δ evaluation shared).
   - Δμ convention: magnitude and sign agree with DFT.
   - The evaluation geometry is identical to eval_r1.
   - Unit tests T1/T2/T4 pass at machine precision.

## 3. Proposed next steps (one variable at a time; MLIP training needs user sign-off)
**Step 1, third-order variational model (X17-3), representability test first (≈ 1 day code + tests, < 1 h GPU).**
- Extend the site energy by the symmetry-allowed third-order invariants:
  (1/6) Γ_i q_i³ (charge-dependent hardness, as in DFTB3) + ½ q_i² (w_i · p_i) (charge-dependent dipole drive) + ½ κ_i q_i |p_i|² (charge-dependent polarisability).
  - Γ, κ: scalar readouts; w: 1o readout.
  - This is the next order of the same Taylor expansion of E[ρ] in the multipoles, i.e. the general route, not a layered-system patch.
- The solve becomes a constrained convex minimisation: Newton steps on the bordered system, each a linear solve as now. Convexity is enforced by bounding the third-order terms so that the Hessian stays positive definite at the solution.
- Gradients of charge-dependent losses: implicit differentiation at the stationary point (one extra linear solve). The energy is variational, so the forces stay Hellmann–Feynman.
- Unit tests: T1 reduces to X17 when Γ = w = κ = 0; T2 stationarity; T3 forces vs FD on a trained model; T4 equivariance.
- **Representability test:** M2-only fit (no energy), 3000 steps, 2 seeds.
  - Pass: δ within ±0.3 Å at the 4 labelled D and rise ≥ 70 %. In addition, the pattern per unit Q must now vary with Q beyond D15, i.e. the x17_shape check shows non-zero drift.
  - Control: the second-order X17 under the identical recipe (expected to fail; isolates the variable).

**Step 2, energy recipe on the fit set (< 1 h GPU).** Same 24 graphs, M2 + E, with R1's LR schedule and EMA. Report the E/atom plateau vs the X17 baseline, then E_int at D 6–30 and Δμ. This decides whether the short-range E_int is reachable before full training.

**Step 3, full training (≈ 1–1.5 day per seed on one L40S; 2 seeds in parallel).** R1 data and splits, E/F + M2, all labelled D in every M2-carrying step. To address the R1-allD confound:
- all labelled triplets in one batch every k batches (k fixed beforehand so the labelled configs appear ~5× per epoch instead of 84×);
- pre-registered oracles O1–O8 as X15, plus the X17 hypotheses.
- Comparison table R0 / R1 / R1-allD / X13-K1 / X17-2 / X17-3.

**Phase B (later, separate decision):** ACKS2-type extension for the constant-charge regime (LaZnAsO), which a QEq-type functional gets wrong by construction.

## 4. Decisions needed from the user
1. Approve Step 1 (third-order terms; implementation + unit tests + representability fit), or keep the second-order model and accept a saturated δ (−0.2…−0.6 Å) as a stated limitation.
2. Approve Steps 2–3 as the training recipe (in particular the "every k batches" fix for over-weighting).
3. Seeds: 2 per configuration (proposed).

## 5. Addendum (same day): Song et al., PRL 137, 168001 (2026), TCCP-MLP
- A variational QEq MLP trained on E/F only, with φ = −∂E/∂n (details in LITERATURE.md). It establishes "thermodynamic consistency" for the open (grand-canonical) case; **X17's variational principle is therefore not new by itself.**
- What stays distinct:
  - dipoles (δ);
  - the closed internal constant-potential regime, where their only non-linearity (via global q_tot) is inactive;
  - the shape-invariance limitation of second-order QEq, and local third-order terms as the extensive fix;
  - the non-variational failure analysis of MACE-SCF.
- **Plan change proposed:**
  - add a control "X17, E/F-only training", which tests TCCP-MLP's E/F-only claim in our regime;
  - frame Step 1 (third-order local terms) explicitly against their global-charge non-linearity.
