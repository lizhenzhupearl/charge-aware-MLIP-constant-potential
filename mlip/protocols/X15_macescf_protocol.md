# X15 — MACE-SCF training protocol for charged-layer stacks (DRAFT 2026-10-15, for user review; NOT approved, nothing run)

Prerequisites (all done):
- X13-K1: kQEq negative result, which motivates dipoles.
- X14: fitness analysis gave "adopt with modifications".
- X14-F1: the FixedPoint form reproduces Q, δ, Δφ/Δμ and E_int with physical parameters. δ is not identifiable from far-field data.
- X14-F2: the default SCF diverges on metallic stacks; Anderson mixing converges in 4–7 steps.

## 1. Question (Rule 11)
- **What:** can a trained MACE-SCF (FixedPoint, l = 1) *learn* the constant-potential physics of metallic charged-layer stacks (Q(g), δ, Δμ, E_int)? It must do so as a by-product of fitting energies/forces plus a small number of partition-free layer labels, not by being told the answer.
- **Why:** this is the first MLIP that would carry the physics of Paper C. F1 showed that the functional form *can* represent it, but not that training *finds* it.
- **What it unlocks:** Paper C's MLIP section moves from a "requirements" analysis to a working, validated model, with a negative or positive answer to "is E/F enough?".

## 2. Physics requirements and how each is enforced
| requirement | source | how it is handled |
|---|---|---|
| global Fermi equilibration (closed cell) | Paper C §requirements, F1 | `constant_charge=True` (built in) |
| Δμ between layers | X4 | learned (environment-dependent response); **tested** against Δμ_iso, never a label |
| δ: induced sheets outside the atomic planes | X4b, K1, F1 | l = 1 dipoles. **Identifiability fix** (F1): partition-free layer first-moment label + intra-layer separation regulariser |
| metallic screening (large response) | F1, F2 | **Anderson SCF** (F2); without it training is pushed toward under-screening |
| no partition-dependent labels | Paper A principle | no Hirshfeld/Bader/DDEC charges or dipoles anywhere |

## 3. Model
- **Architecture:** MACE-SCF FixedPoint, commit 2955ca0, mace == 0.3.14, env `envs/macescf` on the GPU server.
  - r_cut 5.0 Å, 2 interaction layers, 64 × 0e + 64 × 1o channels, max_L 1, correlation order 3. These are MACE "small" defaults and are fixed before looking at test data.
  - Density l_max = 1, Gaussian σ = 1.5 Å (paper value, as in F1). k-space cutoff from `gto_basis_kspace_cutoff × 1.5`.
  - OneBodyVariableUpdate (affine response, as tested in F1). A non-linear update only if the linear one fails O1 (pre-registered).
- **Modifications** (monkeypatches in a launcher, no fork; each unit-tested against F1/F2 before training):
  - **M1 — Anderson mixing** in `converge_constant_charge`: history 8, β 0.1, ≤ 50 steps, tol 1e-6. Keeps the Fukui projection and μ update. Test: reproduce the F2 table, and the default loop still works on the paper's NaCl/water fixtures.
  - **M2 — layer losses via `molID`.** Each atom carries a layer id (cation layer = 0, anion layer = 1).
    - Loss on Σ_{i∈layer} q_i vs Q_ind.
    - Loss on the layer first moment Σ (q_i z_i + d_z,i) of the half-layers vs the DFT δ.
    - Both labels are linear in the multipoles and partition-free.
    - Applied only to configurations with isolated-layer references.
  - **M3 — intra-layer separation regulariser:** λ_sep · Σ_layers Var(induced q_i within the layer). λ_sep is chosen by CV on training data, with λ_sep = 0 as an ablation.
- **Training mode:** implicit differentiation through the converged SCF (`linear_solve`/implicit, as in the docs). Unrolled linear-mixing training is not used (F2: it diverges for metals).
  - Risk: implicit mode plus Anderson must be verified (test T3 below). If it fails, fall back to unrolled Anderson with K = 15.
- **E0s:** isolated-atom DFT energies (6 elements, spin-polarised, same PAW/ENCUT, 15 Å box).
  - This fixes X8 flaw #2: all stack data have La:O = Fe:As = 1, so E0s are not identifiable from the data.
  - E0s are fixed, not trained.

## 4. Data
NM only (MACE has no spin; Paper C's charge physics is NM, as in X2/X4).

| set | configs | labels | status |
|---|---|---|---|
| A. separation scans, LaFeAsO / CaFeAsF (X2) | 31 + 31 stacks, D −0.4 … 30 Å | E, F, S | exists |
| B. isolated layers at X4/X4b gaps | 18 + 18 | E, F | exists |
| C. Q_ind, δ for X4 gaps (D 6–30) | 9 + 9 | Q, first moment | exists (planar data) |
| D. X2 dense grid D 2.5–13 | ~22 stacks | E, F, S | inputs prepared, **not submitted** |
| E. **new:** rattled/strained bulk + rattled separated cells | ~150 per compound (σ_rattle 0.03–0.08 Å, strain ±3 %, D ∈ {0, 2, 6, 15}) | E, F, S | **needs approval** |
| F. **new:** isolated layers for E's separated configs (Q/δ labels) | ~40 per compound | E, F (+ planar Δρ → Q, δ) | **needs approval** |
| G. isolated atoms (E0s) | 6 | E | **needs approval** |

- **New DFT cost:**
  - E + F + G ≈ 400 NM single points of 16 atoms, about 5 min each on 32 cores, so ~35 node-hours on the HPC cluster (≈ 40 jobs grouped).
  - D adds ~22 points.
  - All PBE, 700 eV, KSPACING 0.15, as X2.
- LaZnAsO (X10) and Bi4NbO8Cl (X11) are **excluded from training in phase A**. They are used only in phase B (below).

## 5. Splits (no leakage; fixes X8 flaw #4)
- **Train:** all bulk/rattled configs with D ≤ 15 Å, plus isolated layers. Q/δ labels at D = 6, 8, 10, 12, 15.
- **Validation:** 10 % of the rattled configs, by *source geometry* rather than by frame. Used for early stopping only.
- **Test (never seen):**
  - stacks at D = 18, 20, 25, 30 (pure extrapolation in g, as K1);
  - Δμ_iso;
  - E_int at all D (never a label);
  - X5 is excluded (other elements).
- **Revised 2026-10-19 (user: "在划分训练验证和测试的时候，我们按照0.8，0.1，0.1来划分吧", i.e. "split train/validation/test 0.8/0.1/0.1"):**
  - Pool = all configs with D ≤ 15 Å (458).
  - Grouped split, 80/10/10: configs from the same source geometry stay together. That covers a stack and its isolated layers; an X2 stack and the X4 layers at the same D; and the X2 D = 0 stack with the bulk isolated layers.
  - Stratified by compound × {bulk, sep, dense, scan}, seed 2026101901.
  - Result: train 360 / valid 50 / test 48 (78.6/10.9/10.5 %; whole groups move together).
  - **test_extrap** (D = 18–30 Å, 24 configs) is kept outside the 80/10/10 split and never trained on, so the extrapolation oracle O1/O3 stays clean.
  - Valid is used for early stopping only. **O7 is now judged on the in-distribution test split**; valid is reported alongside.
  - Old split backed up on the GPU server as `x15_train/data_split_v1_backup/`.
- **Stress (user 2026-10-19, "应力的话按照a", i.e. "stress per (a)"):** R0–R2 train energies + forces only (compute_stress False, stress weight 0). FixedPoint has no stress path in mace-scf 2955ca0. Consequence: these models are not for variable-cell relaxation.
- **Device (user 2026-10-19, "计算设备我们用b方案", i.e. "device per option b"):** new env `/path/to/envs/macescf_gpu` (clone of macescf + pip torch 2.5.1+cu121); one free L40S on the GPU server.

## 6. Pre-registered oracle (same O1–O4 as K1, plus model-specific checks)
| | metric | threshold |
|---|---|---|
| O1 | Q at test gaps vs Q_ind | ≤ 10 % each |
| O2 | model Δμ (isolated layers, vacuum-referenced) vs Δμ_iso | ≤ 15 % |
| O3 | E_int at g ≥ 9 Å (never trained) vs DFT | ≤ 10 % |
| O4 | δ (potential-drop definition, as in F1) vs δ_ind | ±0.5 Å for g ≥ 7.8 |
| O5 | intra-layer separation: max \|induced species charge\| / Q | ≤ 2 (DFT-free sanity; F1 large-s case was 4.8) |
| O6 | SCF: Anderson converges on every test config | ≤ 50 steps |
| O7 | bulk/rattled test errors | E ≤ 2 meV/atom, F ≤ 50 meV/Å |

## 7. Runs (one variable at a time, Rule 2)
- **R0 — vanilla MACE-SCF:** E/F/S only, no M2/M3, with M1 (otherwise it does not converge). *Question: is E/F enough?*
- **R1 — R0 + M2** (Q and first-moment labels).
- **R2 — R1 + M3** (separation regulariser).

**Hypotheses (written before running):**
- **H15-1:** R0 fits E/F (O7) but fails O1/O2/O4. δ comes out wrong or comes from intra-layer separation (O5), the F1 identifiability problem.
- **H15-2:** R1 passes O1 and O4, and O2 within 15 %.
- **H15-3:** R2 additionally passes O5 without losing O1–O4.
- **Phase B (later, separate approval):** add LaZnAsO and Bi4NbO8Cl. Does one model give constant charge before gap closure and constant potential after?

## 8. Pre-training tests (no training, run first)
- **T1:** M1 reproduces the F2 table.
- **T2:** M2/M3 losses are zero on the F1 hand-set model with DFT-matching parameters, and non-zero otherwise.
- **T3:** implicit gradients with Anderson agree with finite differences on a 16-atom cell (≤ 1 %).

## 9. Budget
- **DFT:** ~40 PBS jobs on the HPC cluster, under the throttle.
- **Training:** GPU server (L40S), ≤ 3 h per run in daytime; R0–R2 ≈ 1 GPU-day in total.
- **Analysis:** 1 day.
- No training until the user approves this protocol (user rule, 2026-10-13).

## 10. Decisions for the user
1. Approve the new DFT data (E, F, G ≈ 400 single points + the D dense grid ≈ 22)?
2. Approve runs R0–R2 (after T1–T3 pass)?
3. Model size: MACE "small" as proposed, or smaller given ~600 configs?
4. Phase B (insulators in training): now or after phase A?

## 11. Option B check (2026-10-15): can MACE-SCF start from a MACE foundation model? (code read only, nothing run)
- **No native support.** There is no foundation, pretrained or fine-tune path in mace-scf (2955ca0); `build_model` constructs `FixedPointCore` from scratch.
- **But a manual transplant looks feasible.** FixedPointCore rebuilds the MACE backbone from the same mace blocks under the same attribute names (`node_embedding`, `radial_embedding`, `spherical_harmonics`, `interactions`, `products`, `readouts`, buffers `r_max`/`atomic_numbers`/`num_interactions`, single `heads`; fixed_point_core.py). mace 0.3.14's `finetuning_utils.load_foundations_elements` operates on exactly these attributes and slices the 89-element foundation down to our element table.
- **Required adaptations:**
  1. All backbone hyperparameters must equal the foundation's (r_max 6, 128 channels, max_ell 3, correlation 3, RealAgnosticResidual interactions, radial MLP). This makes the FixedPoint model foundation-sized (~5M params), heavy for implicit SCF training on ~600 configs.
  2. FixedPointCore has **no `scale_shift` block**, so call with `use_scale=False, use_shift=False` and fold the foundation scale/shift into the readout weights by hand (~20–40 lines).
  3. The electrostatic heads (source maps, field-update blocks) stay randomly initialised in any case.
- **Conceptual problem:** the foundation's short-range energy was fitted *without* explicit electrostatics, so it already absorbs part of the electrostatic energy implicitly. Adding the explicit SCF electrostatics on top double-counts unless the readouts are retrained. This brings back the X8 fine-tune issues (forgetting, E0s, learning rate).
- **Not verified by a real load test.** A dry-run on the GPU server CPU (instantiate FixedPointCore, transplant MACE-MP weights, compare energies on one structure) would confirm it, in < 1 h, with no training.
- **Recommendation: Option A (from scratch)**, consistent with the user's preference (2026-10-15). Keep Option B as an optional later ablation only.

## 12. Decision (user, 2026-10-15): Option A, train MACE-SCF from scratch ("用A方案吧", i.e. "go with option A")
Open items 1–4 of §10 still need explicit user approval before any DFT submission or training.

## 13. APPROVED (user, 2026-10-15: "批准", i.e. "approved", after the Anderson-mixing explanation)
- Item 1 (DFT data, ~420 single points) is approved.
- Items 2–6 are approved at the defaults stated in §3–§8 and summarised in the chat:
  - small model: r_cut 5 Å, 2 layers, 64×0e + 64×1o, max_ell 2, l = 1 multipoles, σ 1.5 Å;
  - M1 Anderson (with a restart on residual growth), M2 layer charge / first-moment losses, M3 separation regulariser (λ by CV on training data only);
  - gap split (train D ≤ 15, test D ≥ 18); oracle O1–O7;
  - runs R0 → R1 → R2;
  - insulators deferred to phase B (separate approval).
- Order: data generation and T1–T3 first. Training R0–R2 starts only after the data are done AND T1–T3 pass; the T1–T3 results are shown to the user before R0.

## 14. Decisions after T1–T3 (user, 2026-10-19: "同意用(a)，写进协议，可以开始R0", i.e. "agree to (a), write it into the protocol, R0 may start")
- **T1–T3 accepted** with the documented deviations: M1 μ update from the map-output Q; restart only after ≥ 8 Anderson steps; convergence on the residual; gradients via `linearize_solve` (not `implicit`).
- **M2 layer-moment label = INDUCED moment (option a).** Label: DFT δ / first moment from Δρ = ρ_stack − ρ_cation_iso − ρ_anion_iso (as Paper A / F1).
  - Model side: the two isolated layers of each labelled stack are evaluated in the same forward pass (extra graphs in the batch, same geometry, same half-layer cut). The model's induced moment = stack moment − Σ isolated-layer moments, linear, so gradients flow through all three graphs.
  - Layer-charge loss is unchanged (isolated layers are neutral: total = induced).
  - Monitor: model net charge of each isolated layer (should be ≈ 0); added as check O8 (|Q_iso| ≤ 0.02 e per layer).
  - Option (b) (total half-layer moments) kept only as an optional ablation; not run by default.
- **R0 approved.** Order unchanged: R0 → (user sees R0) → R1 → R2. Engineering requirements for the launcher (from T1–T3): patch `fixed_point_runner` before building any runner; no compiled mode; count/trap FixedPointWrapper fallbacks; molID present in arrays_keys; rattles < 0.3 Å.

## 15. M2 moment convention for R1 (user, 2026-10-19: "用(A)，开始R1吧", i.e. "use (A), start R1")
- Problem found before implementing (see EXPERIMENTS "X15 — R1 BLOCKED"): atom-assigned half-moments (Gaussian σ 1.5 Å ≈ half-layer thickness) differ from the spatial δ_ind / O4 definition by 0.3–1.5 Å, depending on the model. In addition, (Q_ind, δ_ind) fix only the per-gap combination, not 4 half-moments.
- **Decision (A):**
  - Induced moments stay option (a): stack − both isolated layers, in the same forward pass.
  - Model half-moments are computed **spatially**: each atom's Gaussian charge and dipole is cut at the layer centre. Upper half: q[rΦ(r/σ) + σφ(r/σ)] + d_z Φ(r/σ). Lower half: q[rΦ(−r/σ) − σφ(r/σ)] + d_z Φ(−r/σ). Both are linear and differentiable, and they sum to q r + d_z.
  - Loss on the per-gap pair P = M_cat,up + M_an,lo (and the mirror gap), label P = (Q_ind/2)(h_c + h_a + δ_ind), with h_c and h_a the half-thicknesses from the stack geometry. This is equivalent to the X4 identity Δφ_ind = Q_ind(g − δ_ind)/(2ε0A), i.e. exactly what O4 measures. Check: reproduces δ_φ to 2.5e-4 Å.
  - The layer-charge loss is unchanged.
- **Labelled set:** train-split X2 stacks at D = 6, 8, 10, 15 (both compounds; 8 stacks + 16 X4 isolated layers). D = 12 is in valid → evaluation only.
- The new functions must pass the zero-loss and finite-difference gradient tests before training.

## 16. M1b: SCF solver variant for the nonlinear update (user, 2026-10-20: "修好非线性更新下的 SCF 收敛问题，再做更长的拟合检验", i.e. "fix the SCF convergence under the nonlinear update, then run a longer fitability test")
- **Definition.** M1b = M1 (§3, §14 deviations unchanged: history 8, β 0.1, μ from the map-output Q, restart after ≥ 8 steps, cap 50, tol 1e-6) plus two changes. Both are inactive whenever M1 works:
  1. **safe_solve.** If the Anderson least-squares matrix of a graph is singular (exactly what happens once its residual differences vanish), M1 raised `torch.linalg.solve` LinAlgError and crashed the run. M1b skips the Anderson correction for that graph in that step and takes the plain mixing step.
  2. **tot_floor = 0.01 e/V.** The total softness Σ_i dq_i/dμ of a graph is floored in magnitude at 0.01, keeping its sign; an exact zero is treated as negative, the physical sign. The floored value is used in the Fukui projection and the Newton μ step.
     - M1 used Σ_i dq_i/dμ unfloored down to 1e-6. Near zero, Δμ is clamped at ±1 V per step and the Fukui weights blow up.
- **Implementation.** `x15_m1b.converge_constant_charge_m1b` (`x15_train/r1b/`, local `mlip/X15_tests/r1b_fit/`). It is an instrumented copy of M1: with no overrides it is M1, plus per-iteration residual recording. Knobs: history, beta, restart_factor, restart_grace, max_steps, safe_solve, tot_floor, mu_clamp.
- **Evidence** (EXPERIMENTS "X15 — M1b"). Judged by SCF metrics only.
  - The failures under MLPNonLinearity are dominated by **non-existence** of the constant-charge fixed point in the early fit. No solver can fix that.
  - M1b fixes the two genuine solver defects, leaves the R1 linear model bit-for-bit equivalent, and passes T3-style FD checks.
- **Not changed:** the FixedPointWrapper fallback policy. A batch with a graph that has no fixed point still falls back to unrolled SCF, and that is counted and reported.
