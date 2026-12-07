# X17 retraining with a planar-integrated Q label. Protocol DRAFT (2026-11-10; user decision "1选A")

Status (2026-11-10, after wave 1): **DISCARD by the rule in §6** (H-P2 fails at D6 and D8, H-P3 W criterion fails as written, H-P4 and H-P5 fail). Wave 2 not run. Result in EXPERIMENTS.md, "X17 planar-Q retraining, wave 1: RESULT".

Earlier status: **draft for user review. Nothing is implemented in the trainer and nothing is trained until the user approves** (rule: mlip-finetune-supervision).

## 1. Why
- The DFT label Q is the induced density Δρ = ρ_stack − ρ_cat − ρ_an integrated from the layer centre to the two gap midplanes.
- The trainer and the evaluator compare it with the model's monopole sum per layer.
- The model's charges are σ = 1.5 Å Gaussians with dipoles. At small gaps part of that charge lies beyond the midplane, so the two quantities differ (dipole audit, EXPERIMENTS 2026-11-10):
  - pnictides, labelled r 7.5: planar / monopole sum = 0.65–0.70 (D6), 0.75–0.77 (D8), 0.86–0.88 (D10), 0.985 (D15), 1.00 (D30);
  - Al|Pt, labelled: 0.85 (D6), 0.97 (D8), 1.00 (D ≥ 10).
- Consequence: the present labelled models were trained towards too little physical charge at D6–10 (planar Q / Q_DFT 0.65–0.69 at D6 for the pnictides).

## 2. The one change
Only the definition of the model-side layer charge changes, in the label loss and in the oracle. Everything else is the Step 3c recipe.

- **New model-side quantity.** For a labelled stack with induced multipoles Δx_i = x_i(stack) − x_i(isolated layer at the stack geometry), i over all atoms of both layers:

  Q_planar = Σ_i Σ_images [ Δq_i (Φ(b_i) − Φ(a_i)) + Δp_z,i (g(a_i) − g(b_i)) ],

  with a_i = z_lo − z_i, b_i = z_hi − z_i, z_lo and z_hi the two gap midplanes that bound the cation layer, Φ the Gaussian cumulative distribution of width σ = 1.5 Å and g its density. Images k = −1, 0, +1 along c. Analytic and differentiable; no grid.
- **Midplanes** are fixed numbers per stack, computed from the atomic planes exactly as in the DFT analysis (analyze_x4 / analyze_C2: midpoint between the facing outer planes).
- **Isolated-layer multipoles** come from the partner graphs (roles 2 and 3) that are already in the label batch. The anion-layer charge is −Q_planar by construction, so the loss uses one number per stack:

  L_Q = ⟨ (Q_planar − Q_DFT)² / Q_DFT² ⟩_stacks.

  (The old loss summed the two layers; the factor 2 is absorbed by using weight 2 on L_Q, so the relative weight of the Q term is unchanged.)
- **Not changed:** DFT labels (same numbers), the Δμ_s label and its layer-constrained solve (monopole constraint; evaluated at D15, where planar and monopole sum agree within 1.5 %), the W(q) labels, K = 18, w_lab = 100, W_scale = 0.1 eV, schedule 231 + 100 epochs, r_max 7.5 Å, data splits, seeds.

## 3. Checks before any run (reported; all must pass)
- **(q1)** Analytic Q_planar equals the grid integration of x17_dipole_audit.py within 1e-6 e, on the existing labelled states (pnictide r 7.5 s1; Al|Pt L-raw s1), all labelled stacks.
- **(q2)** Atom correspondence: positions of each partner graph equal the stack subset in the same order within 1e-6 Å; otherwise matched by position and the mapping is stored.
- **(q3)** Gradient of L_Q with respect to the parameters against finite differences, ≤ 1e-5 relative (as unit test T6).
- **(q4)** Midplanes equal those of the DFT analysis within 1e-6 Å.
- **(q5)** At D15 the new and old Q of the existing states agree within 2 %.
- **(q6)** Smoke test, 50 steps, both systems.

## 4. Runs
**Wave 1 (4 runs; the test of the change):**

| run | system | energies | labels | compares with |
|---|---|---|---|---|
| P-pn s1, s2 | pnictides, r 7.5 | DFT | planar Q + Δμ_s + W | step3c/full_r75, step3d/full_r75_s2 (same seeds) |
| P-c2 s1, s2 | Al\|Pt, r 7.5 | raw VASP | planar Q + Δμ_s + W | L-raw s1, s2 (same seeds) |

Seeds 2026101902 and 2026102401. One variable per comparison: the Q definition.

**No retraining needed:** all E/F-only runs (no labels). They are re-evaluated with the planar oracle (pnictide r 7.5 seed 2 is the one not yet done).

**Wave 2 (10 runs; only after wave 1 passes §6 and the user confirms):** the other labelled models used in the paper, so that every labelled number shares one definition:
- pnictide labelled r 5 × 2 seeds and r 9 × 2 seeds (Fig. 3b,c);
- transfer test A1, A2, A3 × 2 seeds (Fig. 4c).

## 5. Hypotheses (written before implementation)
- **H-P1 (accuracy kept):** test E MAE ≤ 2 meV/atom and F MAE ≤ 50 meV/Å for all four runs.
- **H-P2 (the purpose):** planar Q / Q_DFT within ±10 % at every gap, labelled and unlabelled: D = 6–30 (pnictides, both compounds) and D = 6–25 (Al|Pt), both seeds. Also reported: ±5 %.
- **H-P3 (long range unchanged):** at D ≥ 18, Q within ±5 %; Δμ (vacuum route) within ±5 %; held-out W within 50 meV. Same thresholds as Step 3.
- **H-P4 (E_int at intermediate gaps; uncertain):** the pnictide residual at D8–12 (present models +13…+26 % at r 7.5) decreases by ≥ 5 percentage points on average over D8, 10, 12, both compounds, same seed.
  - Basis of the expectation: the present models carry 7–20 % too little planar charge there, which removes roughly 7–8 % of E_int through the capacitor term. This cannot account for the whole residual.
  - Also reported: the original Step 3 oracle (±20 % at D6–10, ±10 % at D ≥ 12).
- **H-P5 (no compensation through the site terms):** site share of the charging curvature at D6 not above the present models (22–35 % pnictides) by more than 5 percentage points.
- **Reported without pass/fail:** δ at all gaps (La known to miss by 0.6 Å), dipole share of δ, monopole sum next to planar Q, max |p_i|, E_int for Al|Pt against raw and corrected VASP.

## 6. Decision rule
- **H-P1, H-P2, H-P3 pass for both systems and both seeds:** KEEP. The planar models replace the present labelled models in the paper; wave 2 is proposed to the user.
- **H-P2 fails only at the smallest gap (D6) while H-P1 and H-P3 pass:** the σ = 1.5 Å basis cannot place the DFT charge within 2.3–3 Å of the atomic planes. KEEP for D ≥ 8; the paper states the limit. No change of σ or basis without a new pre-registration.
- **H-P1 fails (energy cost) or H-P3 fails (long range degraded):** DISCARD the planar label as a training target. The paper keeps the present models, restricts Q claims to D ≥ 15 and reports the planar numbers of the audit (the former option B).
- **H-P4 and H-P5** do not decide KEEP/DISCARD; they are reported as passed or failed.
- No retuning of weights, K or schedule in any outcome.

## 7. Budget and placement
- Implementation and checks q1–q6: about half a day, evaluation only.
- Wave 1: 4 runs × ≤ 3 h on the GPU server GPUs 3–6 (≈ 12 GPU-h), daytime-compatible.
- Wave 2: 10 runs × ≤ 3 h, two batches of 5 (≈ 30 GPU-h).
- Figures: any redrawn or new figure is written under a new name (fig*_v3_*.pdf/png); existing figure files are not overwritten (user, 2026-11-10).
- Outputs: mlip/x17/planar/<run>/ and mlip/x17c2/P-c2_s<seed>/ on the GPU server; trainer copies x17_step3p.py and x17c2_step3p.py (the existing trainers stay unchanged).

## 8. Decisions needed from the user
1. Approve the definition in §2 (sharp midplane cut of the model's induced Gaussian density, isolated layers subtracted).
2. Approve wave 1 (4 runs) with the hypotheses and decision rule above.
3. Wave 2 scope: all 10 runs, or only those needed for figures that stay in the v3 paper.
