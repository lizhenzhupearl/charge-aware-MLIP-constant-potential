# X20: subsystem levels only. Does W(q) of the isolated subsystems fix the charge transfer of the pair without any pair label? Protocol (2026-11-10)

Status (2026-11-10, after the runs): **KEEP by the rule in §6** (H-W1…H-W4 pass in both systems, both seeds). Result in EXPERIMENTS.md, "X20 ... RESULT".

Status: **approved by the user on 2026-11-10 ("可以，写预注册并排上")**. Written before implementation and before any run.

## 1. Why
- The paper's ending reads as "E/F cannot fix the charge transfer, so we label the charge transfer". The physical picture behind the labels is stronger and has not been tested in its pure form:
  - S2 (Al|Pt, eight seeds): Q/Q_DFT is spread from −1.3 to +1.4, but Δμ/(Q/Q_DFT) = 1.5–1.6 eV in every model (ideal 1.571). The E/F-trained model has the capacitor; it does not know its state of charge.
  - What sets the state of charge is the Fermi level of each subsystem, which the shift and sign symmetries leave open. That is a property of each subsystem alone.
- Existing evidence (transfer test A1–A3): CaFeAsF stacks without stack labels have Q within 3 % when W(q) is given for all four layers; without W they fall back to the E/F-only error. But in those runs the LaFeAsO stacks still carried Q and Δμ_s labels. "Levels alone suffice" is therefore not shown.

## 2. The one change (against the present labelled recipe, Step 3c)
- **No stack labels at all:** the Q(D) and Δμ_s terms are removed for every compound.
- **Kept:** the W(q) term for all isolated subsystems (pnictides: La4O4, Ca4F4 and the two Fe4As4 layers; Al|Pt: the Al and Pt slabs), q ∈ {−0.15, −0.05, 0, +0.05, +0.30} trained, q = +0.15 held out; W_scale 0.1 eV; w_lab = 100; one label step every K = 18 E/F steps; schedule, r_max 7.5, data, seeds unchanged.
- Trainer copies x17_step3w.py / x17c2_step3w.py with a mode "wonly" (existing trainers untouched).

## 3. Checks before any run
- (w1) In mode "wonly" the label step uses the same W loss and the same B2 graphs as mode "full" (printed list of tags identical to an existing full run).
- (w2) smoke test, 50 steps, both systems.

## 4. Runs
4 runs: pnictides and Al|Pt (raw energies), seeds 2026101902 and 2026102401. Compared with the same-seed E/F-only runs (no labels) and labelled runs (Q, Δμ_s, W).

## 5. Hypotheses
- **H-W1 (accuracy):** test E MAE ≤ 2 meV/atom, F MAE ≤ 50 meV/Å.
- **H-W2 (direction):** correct sign of Q and of Δμ in all four runs. (E/F-only, same seeds: Al|Pt both reversed; pnictides both correct.)
- **H-W3 (the claim):** at D ≥ 18 Å (never trained, beyond the cutoff): planar Q/Q_DFT within ±10 %, and Δμ (vacuum route) within ±5 %, for every compound and both seeds. Also reported: ±5 % on Q.
- **H-W4 (levels):** held-out W(q = +0.15) not worse than the labelled runs of the same seed by more than 20 meV.
- **Reported without pass/fail:** Q at D6–15, δ, E_int at D ≥ 15 against DFT, Δμ/(Q/Q_DFT).
- **Expectation, stated honestly:** Δμ should be right, because W_cat(0) − W_an(0) = Δμ_iso is in the labels. Q then depends on the capacitance learned from E/F alone; from S2 I expect it within about 5 % for Al|Pt. For the pnictides I am less sure: the A3 arm (W for the La layers only) gave errors of 9–36 %, and the La4O4 level itself is fitted poorly (≈ 125 meV).

## 6. Decision rule
- H-W1…H-W4 pass in both systems: KEEP. The paper's statement becomes: the charge transfer of a pair needs no pair label; the levels of each subsystem suffice (pair labels remain an option for the small-gap detail). Abstract and labels section are rewritten around this.
- H-W2 passes but H-W3 fails on Q (direction and Δμ right, size off by more than 10 %): the levels fix the direction and the driving force, not the size; pair labels are needed for the magnitude. The paper keeps the present formulation and says this.
- H-W2 fails: DISCARD the picture "levels fix the state of charge" for this model; reported as a negative result.
- Different outcomes for the two systems are reported per system; no pooling.
- No retuning in any outcome.

## 7. Budget
4 runs × ≈ 85 min on the GPU server GPUs 3–5, queued behind X19; evening / night, within the overnight rule.

## 8. Amendment (2026-11-10, 21:50 SGT; user "选A，补跑r=5和r=9的训练"): levels-only models at r_max 5 and 9 Å
- **Why:** the user chose to make the levels-only models the headline models of the paper. The cutoff figure (r 5 / 7.5 / 9) then needs levels-only models at r 5 and r 9.
- **Runs (4):** pnictides, x17_step3w.py --mode wonly, r_max 5.0 and 9.0, seeds 2026101902 and 2026102401; everything else as §2. One variable against the r 7.5 levels-only runs: r_max. Compared with the same-seed labelled models (step3/full_s1, full_s2; step3d/full_r9_s1, full_r9_s2).
- **Hypotheses (written before the runs):**
  - **H-W5:** test E MAE ≤ 2 meV/atom, F MAE ≤ 50 meV/Å (labelled r 9: 1.62 meV/atom).
  - **H-W6:** correct sign; at D ≥ 18 planar Q/Q_DFT within ±10 % and Δμ within ±5 %, both compounds, both cutoffs, both seeds.
  - **H-W7 (equivalence with the labelled models):** planar Q/Q_DFT within 0.02 of the same-seed labelled model at every D ≥ 10.
  - Reported: Q at D6–8, E_int(D), held-out W.
- **Decision rule:** all pass → the levels-only models replace the labelled ones in every figure. H-W6 or H-W7 fails at one cutoff → that is reported as a cutoff dependence of the levels-only route, and the user decides between A and B again. No retuning.
- **Budget:** r 5 ≈ 60–70 min, r 9 ≈ 100–110 min each; GPU-server GPUs 3–5, evening (overnight rule).
