# X19: supervising the pair at every labelled gap (planar Q and induced potential drop Δφ). Protocol (2026-11-10)

Status (2026-11-10, after the runs): **DISCARD by the rule in §6** (H-X2, H-X3 for La, H-X5 fail; compensation as with the planar-only label). Result in EXPERIMENTS.md, "X19 ... RESULT".

Status: **approved in substance by the user on 2026-11-10** ("可以试着去训练，但是不必在正文过多陈述，不作为重点。误差一先不追"): try the second-moment label as a remedy for the small-gap charge error; it goes into the limitations part of the paper, not into the main line. The E_int cutoff-edge error is not pursued. Written before implementation; hypotheses below are fixed before any run.

## 1. Why
- Labelled models: planar Q/Q_DFT 0.65–0.69 / 0.80–0.84 / 0.90–0.94 at D6 / 8 / 10 (pnictides).
- Planar-Q label alone (X17 planar, DISCARDED): Q rose, but through inflated monopoles and dipoles; δ moved 0.9–1.6 Å away from DFT.
- Basis test of 2026-10-20: the basis can represent Q (8 %) and δ (0.2 Å) at every gap. One number per stack does not fix the induced profile.

## 2. The one change (against the present labelled recipe, Step 3c)
- The Q label of each labelled stack (D = 6, 8, 10, 15) becomes a pair of numbers, both partition-free and both linear in the induced multipoles Δx = x(stack) − x(isolated layer):
  - **Q_pl**: planar-integrated induced charge between the gap midplanes (x17_planar.py, as in the planar protocol);
  - **Δφ**: induced electrostatic potential difference between the two layer centres, from the planar-averaged model density (Gaussian monopoles and z-dipoles, periodic, G = 0 dropped), the same quantity the evaluator uses for δ.
- DFT targets: Q_DFT (planar) and Δφ_DFT = Q_DFT (g − δ_DFT) / (2 ε0 A), with Q_DFT, δ_DFT, g from the DFT analysis already used by the evaluator. No new DFT.
- Loss: L = ⟨2 (Q_pl − Q_DFT)²/Q_DFT²⟩ + ⟨(Δφ − Δφ_DFT)²/Δφ_DFT²⟩ + (Δμ_s term) + (W term); w_lab = 100, K = 18, W_scale 0.1 eV, schedule, r_max 7.5, seeds, data: unchanged.
- Δφ and δ are equivalent given Q: δ = g − 2 ε0 A Δφ / Q. Δφ is used because it is linear in the multipoles and is itself the conjugate of Q.

## 3. Checks before any run
- (c1) Δφ from the new linear weights equals the evaluator's Δφ (x17_eval.gap_and_delta) within 1e-6 V on the existing labelled states, all labelled stacks, both systems.
- (c2) Gradient of the Δφ loss against finite differences ≤ 1e-5 relative.
- (c3) Δφ_DFT from the tables against the capacitor identity: |Δφ_DFT − Δμ_iso|/Δμ_iso ≤ 2 % at D ≥ 8 (pnictides; 6 % at D6 known), ≤ 1.1 % for Al|Pt at g ≥ 6.
- (c4) smoke test, 50 steps, both systems.

## 4. Runs
4 runs: pnictides and Al|Pt (raw energies), seeds 2026101902 and 2026102401. Compared with the present labelled models of the same seeds and with the planar-only runs.

## 5. Hypotheses
- **H-X1 (accuracy kept):** test E MAE ≤ 2 meV/atom, F MAE ≤ 50 meV/Å.
- **H-X2 (charge):** Q_pl/Q_DFT within ±10 % at every gap (D6–30 pnictides, D6–25 Al|Pt), both seeds.
- **H-X3 (position):** δ, evaluated with Q_pl (δ = g − 2ε0AΔφ/Q_pl), within ±0.3 Å of DFT at every gap. (Present models at large D: La −0.6 Å, an open item; this label could repair it at D ≤ 15, not necessarily beyond.)
- **H-X4 (long range kept):** at D ≥ 18: Q ±5 %, Δμ ±5 %; held-out W not worse than the present models by more than 20 meV (the La4O4 level is known to miss by ≈ 125 meV; the threshold is relative for that reason).
- **H-X5 (no compensation):** monopole sum of the cation layer ≤ 1.5 Q_DFT at D6; site share at D6 not above the present models by more than 5 points.
- **Uncertain, stated:** the basis test shows that a solution exists; whether the variational response with local parameters reaches it is the question. I expect H-X2 and H-X3 to pass at D ≥ 8 and do not know for D6.
- **Not expected to change:** E_int at D8–12 (cutoff-edge remainder; not pursued).

## 6. Decision rule
- H-X1…H-X5 pass (both systems, both seeds): KEEP; the paper states in the limitations paragraph that supervising the pair at each gap removes the small-gap charge error, details in the SI. The headline models of the paper stay as they are unless the user decides otherwise.
- H-X2 and H-X3 pass for D ≥ 8 only: KEEP for D ≥ 8, stated as such.
- H-X1 or H-X4 fails, or H-X5 fails (compensation again): DISCARD; the paper keeps the present limitation statement.
- No retuning in any outcome.

## 7. Budget
Implementation and checks: evaluation only. 4 runs × ≈ 85 min on the GPU server GPUs 3–5 after the S3 seed runs finish (evening; within the overnight rule). Arm C of X18 runs afterwards.
