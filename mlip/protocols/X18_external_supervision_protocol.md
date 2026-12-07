# X18: other supervision routes on the same two closed systems. Protocol DRAFT (2026-11-10)

Status (2026-11-10): **APPROVED by the user ("行，同意你的方案"): L-a (published LES code, new environment), C-b first (inventory of stored CHGCAR; DDEC6/Bader), hypotheses and readings as written, feasibility step first.**

Earlier status: **draft for user review. Nothing is installed, implemented or trained until the user approves** (rule: mlip-finetune-supervision). User, 2026-11-10: "我们可以测LES，也可以做3" (test LES, and also the charge-label model).

## 1. Why
The PRL offers a supervised training scheme (conjugate-pair labels). Two questions a referee will ask are not answered by our runs:
- **(L)** Does the most used label-free route, latent charges learned from E/F (LES), give the pair (Q, Δμ) in a closed two-conductor system?
- **(C)** Does the standard supervised route, atomic partial-charge labels (4G-HDNNP style), give the pair? If it does, our labels are one option among two; if not, the pair labels are needed.

What is already known (not to be re-tested): E/F-only with our variational model (Al|Pt reversed, pnictides +19…52 %); E/F-only MACE-SCF (reversed). Zero-shot foundation models (MACE-POLAR-1, ReaxNet) were out of domain and do not count.

## 2. Systems and data (unchanged)
- Pnictide set: 360 / 50 / 48 train / valid / test, extrapolation set D18–30 (24).
- Al|Pt set: 245 points, raw VASP energies, test = unrattled stacks D12, D18–25 with slabs.
- Same splits, same seeds (2026101902, 2026102401), r_max 7.5 Å, 231 + 100 epochs where the code allows.

## 3. Arm L: latent charges from E/F (LES)
- **Code (decision L-a, recommended):** the published LES library with its MACE interface, in a new environment on the GPU server (the present envs have mace-torch 0.3.14 without LES; they are not modified). Backbone settings as ours (2 layers, 64×0e + 64×1o, ℓmax 2, correlation 3). Training on E/F only.
  - Alternative L-b: a latent-charge arm inside our own code (local charge readout, Gaussian Coulomb energy, no equilibration). Cleaner one-variable comparison, but not "the" LES; only if L-a cannot be installed.
- **Read-out, fixed now:**
  - layer latent charge Q_lat(D) = Σ of the latent charges of the cation layer (stack) minus the same sum for the isolated layer at the stack geometry; also the planar-integrated value with the LES smearing width;
  - LES has no chemical potential, so Δμ and W(q) do not exist in the model: reported as "not available", not as a failed number;
  - E_int(D) and test E/F as for our models.
- **Hypotheses (written before any run):**
  - **H-L1:** test E MAE ≤ 2 meV/atom and F MAE ≤ 50 meV/Å (both systems, both seeds).
  - **H-L2 (range):** the latent charge of an atom depends only on its receptive field (2 × r_max = 15 Å). For stacks whose facing planes are further apart than that, Q_lat = 0 exactly; DFT has Q ≠ 0 at every gap (0.03–0.10 e at D = 18–30 Å). Pnictides: facing planes are > 15 Å apart from D ≈ 25 Å; Al|Pt: from D = 18 Å. Prediction: |Q_lat| < 1e-6 e there.
  - **H-L3 (energy tail):** with Q_lat = 0 the model has no D-dependent energy beyond the receptive field: |E_int| < 1 meV per cell at those gaps (DFT −26…−44 meV for the pnictides at D25–30).
  - **H-L4 (sign and size inside the range, reported):** sign of Q_lat at D6–15 for each seed; ratio to Q_DFT after the best single rescaling. No pass/fail: the scale of latent charges is not fixed by E/F (Ibrahim 2026).
  - **AMENDMENT to H-L3 (2026-11-10, 14:35 SGT; arm L runs at epoch < 60, nothing evaluated):** H-L3 as first written is wrong in reasoning. Zero *induced* charge does not give zero interaction: LES does not make each layer neutral, so the two layers can carry frozen net latent charges, and their Coulomb interaction changes with the gap. Paper C (tab:req, row "local (latent) charges + Ewald", prediction of 2026-10-13, test B5 never run) already states the correct form. **H-L3 (amended):** beyond the receptive field E_int(D) is that of two frozen charge distributions: linear in D with slope ∝ (frozen layer charge)², or flat if that charge vanishes. In neither case does it follow the DFT form −½QΔμ ∝ −1/(g − δ). Test: the frozen net latent charge per layer is reported; E_int at D ≥ 18 (Al|Pt) / D ≥ 25 (pnictides) is compared with DFT and with the frozen-charge form. "Not as predicted" = E_int within ±10 % of DFT at those gaps.
- **Reading:** H-L1 pass and H-L2, H-L3 as predicted → a latent-charge model is accurate in E/F and cannot represent the closed-system pair beyond its receptive field, by construction. If H-L2 or H-L3 is NOT as predicted (e.g. the implementation carries long-range information into the charges), that is reported and the claim about LES is dropped.
- **Runs:** 2 systems × 2 seeds = 4. Budget ≤ 3 h each (to be confirmed by a 50-step timing test), GPU-server GPUs 3–7.

## 4. Arm C: atomic partial-charge labels
- **Model:** ours (variational multipole model, unchanged). **One variable against the labelled runs: the label.** The pair labels (Q planar/layer, Δμ_s, W) are replaced by a per-atom charge loss L_q = ⟨(q_i − q_i^ref)²⟩ on all training structures, weight chosen once by the rule "label loss term equal to the E/F loss at epoch 0 of stage 2" (no tuning afterwards). Dipoles are not labelled.
- **Reference charges (decision C-a / C-b, needs a feasibility check first):**
  - C-a: Hirshfeld charges, as in 4G-HDNNP. Needs a VASP rerun of every training structure with IVDW = 20 (charges printed; energy not used). ≈ 700 single points on the HPC cluster (PBS only).
  - C-b: Bader or DDEC6 charges from the stored CHGCAR files. No new DFT if the CHGCARs of all training structures are still on the HPC cluster scratch (to be checked on the login node with ls only). Bader without the core density (AECCAR) is less reliable; DDEC6 needs the chargemol program.
  - Recommendation: C-b with DDEC6 if the CHGCARs exist, else C-a.
- **Hypotheses (written before any run):**
  - **H-C1:** test E MAE ≤ 2 meV/atom, F MAE ≤ 50 meV/Å.
  - **H-C2 (sign):** correct sign of Q and Δμ in both systems, both seeds (the labels carry the sign).
  - **H-C3 (size; uncertain, no direction predicted):** planar Q/Q_DFT within ±10 % at D18–30 (pnictides) and D18–25 (Al|Pt); Δμ (vacuum route) within ±5 %.
  - **H-C4 (level):** held-out W(q = +0.15) within 50 meV. Expected to FAIL: neutral-cell atomic charges do not fix the level μ (χ → χ + χ0 leaves all neutral-cell charges unchanged).
- **Reading:** H-C2 pass, H-C3 or H-C4 fail → partial-charge labels fix the direction but not the thermodynamic pair; the pair labels are needed. All pass → atomic-charge labels are an alternative route, and the paper says so (our labels then have the advantages of being partition-free and needing ≈ 30 labelled points instead of charges for every structure).
- **Runs:** 2 systems × 2 seeds = 4.

### Arm C amendment (2026-11-10; user "选2")
- **Inventory on the HPC cluster (listing only):** CHGCAR kept for 142 of 408 X15 structures (per compound: dense 11, iso 40, sep 20), 44 X2 stacks, 36 X4 isolated layers, 26 B2 charged layers; Al|Pt: 45 in data/ (unrattled ref stacks, ref isolated slabs, charged slabs). No AECCAR anywhere; no bader / chargemol installed. C-b (DDEC6 / Bader from stored files) is therefore not possible.
- **Chosen route (option 2):** Hirshfeld charges (VASP IVDW = 20, as in 4G-HDNNP) only for structures with a stored CHGCAR, restarted with ICHARG = 1 (a few SCF steps); energies of these reruns are NOT used (they contain a dispersion term). New folder dft/X18_hirshfeld on the HPC cluster; source folders are not modified. PBS only.
- **Consequence for the design:** the charge label covers a subset (no rattled bulk; for Al|Pt only the unrattled reference stacks and slabs). The label budget is then comparable to that of the pair labels (tens of graphs), not to 4G-HDNNP practice (all structures). This is stated with the result.
- **Step C0, before any training (pure DFT check, pre-registered now):** from the Hirshfeld charges alone, layer charge Q_H(D) = Σ_cation layer q_H(stack) − Σ q_H(isolated layer). **H-C0:** Q_H/Q_DFT(planar) within ±10 % at D ≥ 15 Å for both systems. If H-C0 fails, a model that reproduces the Hirshfeld charges exactly cannot have the right Q by monopole sum; arm C then tests only whether the variational solve repairs it, and this is stated.
- **Pilot:** two single points (LaFeAsO stack D15, Al|Pt stack D15) to confirm that charges are printed for La and Pt and to time the restart.

### Arm C, loss definition fixed before any charge data are collected (2026-11-10, 16:50 SGT)
- The weight rule of §4 ("equal to the E/F loss at epoch 0 of stage 2") is replaced, because it is undefined in stage 1 and would need a preliminary run. **New, parallel to the pair labels:** L_q = ⟨(q_i − q_i^H)²⟩_atoms / ⟨(q^H)²⟩_all label atoms (relative squared error), weight w_lab = 100, one label step every K = 18 E/F steps on a random minibatch of 24 labelled graphs (the pair-label batch also has 24 graphs). No tuning afterwards.
- **Label set:** structures with Hirshfeld charges that are in the E/F training split and at D ≤ 15 Å, excluding D = 12 Å (validation gap) and everything at D ≥ 18 Å (extrapolation). Matched to the training set by geometry.
- **Not labelled, used only for evaluation:** charges at D12 and D ≥ 18 (H-C0 and the model's Hirshfeld error out of sample).
- Trainer copies `x17_step3q.py`, `x17c2_step3q.py` (mode "qlab"; modes "full" and "efonly" unchanged; original trainers untouched).
- Evaluation as for the other models: planar Q at all gaps, Δμ (vacuum route), E_int, charged-layer levels W(q) from the B2 files (never trained on in this arm), test E/F.

## 5. Order and decision rule
1. Feasibility, no training: LES environment install + 50-step timing; CHGCAR inventory on the HPC cluster. Reported to the user.
2. Arm L (4 runs), evaluation, RESULT entry.
3. Arm C (4 runs) after the reference charges exist.
- KEEP / DISCARD is per arm and concerns only what the paper may say about that route. Our own models are not changed by either arm.
- No retuning after seeing results. Any change of settings forced by the external code (optimiser, schedule) is listed in the RESULT entry.

## 6. Decisions needed from the user
1. Arm L: L-a (published LES code, new environment) or L-b (own implementation).
2. Arm C: reference charges C-a (Hirshfeld reruns, ≈ 700 single points) or C-b (Bader / DDEC6 from stored CHGCAR).
3. Approve the hypotheses and readings above, and the feasibility step.
