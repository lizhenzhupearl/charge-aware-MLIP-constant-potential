# C2: second system class, two elemental metal slabs across vacuum. Protocol DRAFT (2026-10-26; user chose "C-b")

Status: draft for user review. No DFT is submitted and nothing is trained until approved.

## 1. Question
Do the identifiability result and its remedy hold for a system outside the layered pnictides?
- E/F-only training gets Q and Δμ wrong at E/F-only accuracy.
- Thermodynamic-pair labels fix it.

The test case is the textbook closed capacitor: two metals with different work functions, facing each other across vacuum, with no reservoir.

## 2. System (proposal; user decision)
- **Pair: Al(111) | Pt(111).**
  - PBE work functions ≈ 4.0–4.2 eV (Al) and ≈ 5.7–5.9 eV (Pt), so Δμ_iso ≈ 1.6 eV, comparable to the pnictides (1.25–1.59 eV). To be computed, not assumed.
  - Both are non-magnetic, simple metals, cheap.
  - In-plane lattice mismatch ≈ 3 % (a_hex 2.86 vs 2.77 Å). Both slabs are strained to a common a (PBE average), identically in DFT and model.
  - Alternatives: Ag(111) | Pt(111) (mismatch ≈ 4 %, Δμ ≈ 1.3 eV); Al | Cu (Δμ ≈ 0.6 eV, a weaker test).
- **Slabs:** 5 atomic layers each, (2×2) in-plane cell, i.e. 20 atoms per slab and 40 per stack. This is thicker than the pnictide layers, which also tests the thick-slab regime where monopoles might suffice.
- **Gaps:** D = 2, 3, 4, 6, 8, 10, 15 Å (training; D ≤ 4 has orbital contact), 12 (validation), 18, 20, 25, 30 (extrapolation, never trained).

## 3. DFT
- **Settings:** PBE, PAW (Al, Pt), VASP 6.4.3, NM, Methfessel–Paxton smearing 0.1 eV, EDIFF 1e-6, LVHAR + LCHARG. No dipole correction (periodic cell with two gaps, as in the pnictides).
- **Pre-step (E0):** ENCUT (400/500/600 eV) and KSPACING (0.20/0.15/0.12) convergence on one stack at D6 and the two isolated slabs.
  - Pass: Δμ_iso and Q_ind converged to 10 meV and 1 %.
  - About 12 single points.
- **Dataset (≈ 300 single points, 20–40 atoms):**
  - bulk Al and bulk Pt rattled at 3 amplitudes: 2 × 30;
  - isolated slabs rattled: 2 × 30;
  - stacks rattled at D 2–15: 7 D × 10;
  - neutral isolated slabs at every stack geometry (for partition-free Q): 11 D × 2;
  - compressed / dense stacks: 10;
  - extrapolation stacks + isolated slabs at D 18–30: 12;
  - charged isolated slabs for W(q), q ∈ {−0.15, −0.05, 0, +0.05, +0.15, +0.30} e per cell: 2 × 6. Electron addition is capped at |q| ≤ 0.15, given the spill-out found in B2.
- **Analysis as Paper A / X4 / B2:**
  - Q_ind and δ from Δρ;
  - the capacitor identity Q(g − δ)/2ε0A vs Δμ_iso (a generalisation test for Paper A as well);
  - the E_int decomposition into capacitor and remainder, with cross-gap distances;
  - the B2 checks (Janak, cell size, Δμ).
- **Cost estimate:** about 300 points at roughly 10–20 min on 32 cores, i.e. 50–100 node-h. Submitted in waves of ≤ 40 queued jobs (throttle).

## 4. MLIP (after the DFT checks pass)
- **Model:** X17-2, Step 3c recipe. r_max chosen from the DFT decomposition: it must cover the D at which the non-CT remainder falls below 5 % of E_int (expected 7.5–9 Å).
- **Runs (2 seeds each):** labelled (Q + Δμ_s + W) and E/F-only. That is 4 runs, ≈ 3 h each.
- **Oracles:** as Step 3 (O1, O2, O3, O3s, O7, OW, site share), plus the per-slab doping Q per surface atom.

## 5. Hypotheses (written before any calculation)
- **H-C1 (DFT):** the capacitor identity holds within 5 % for g ≥ 6 Å. The remainder decays within ≈ 8 Å.
- **H-C2:** E/F-only reaches E MAE ≤ 2 meV/atom but fails O1 or O2. In particular, Q is wrong at a training gap where E_loc is exactly zero.
- **H-C3:** labelled training passes O1, O2 and O7.
- **H-C4 (monopole question; reported):** the dipole contribution to δ in thick slabs, measured as the fraction of the induced first moment carried by p vs intra-slab q separation.

## 6. Decisions needed from the user
1. Metal pair: Al | Pt (proposed), Ag | Pt, or another.
2. Slab thickness (5 layers proposed) and in-plane cell (2×2).
3. Approve the E0 convergence pre-step (12 points). The full dataset is submitted only after E0 passes.

## Status 2026-10-28: CLOSED without training (user decision "c")
VASP total energies of slab cells carry a vacuum-dependent artefact (dft/C2_AlPt/VACUUM_ARTEFACT.md), so the E/F targets are not trustworthy at the needed level. Al|Pt enters the PRL at the DFT level only (SI S7).

---

# C2 MLIP training with error-source separation. Protocol DRAFT (2026-10-28; user "写出来", i.e. "write it out")
Status: **draft for user review. Nothing is trained until the user approves** (rule: mlip-finetune-supervision). This reopens §4 above under the constraint found in dft/C2_AlPt/VACUUM_ARTEFACT.md.

## A. Question and what each run can answer
- **Question:** does the PRL result (labels needed; E/F alone gets Q/Δμ wrong) hold in an all-metal pair, given that the VASP energies carry a known vacuum-dependent artefact?
- **Artefact-free inputs:**
  - Q(D), δ, Δμ_iso, W(q): from densities and potentials, capacitor identity within 1.1 %;
  - forces: artefact ≈ 1 meV/Å per cell.
- **Contaminated input:** total energies of every configuration with vacuum. Per configuration the error is constant over the rattles of one geometry, up to ≈ 25 meV/cell (Pt). This is exactly the E(D) curve from which an E/F-only model infers charge transfer.
- **Consequence:**
  - The labelled model's Q/Δμ/W results are clean evidence.
  - An E/F-only failure is ambiguous unless the artefact's influence is measured. Hence a raw-vs-corrected E/F-only pair.

## B. Runs (one variable per comparison; 2 seeds each = 6 runs)
| run | energy targets | labels | compares with |
|---|---|---|---|
| **L-raw** | raw VASP | Q(D) + Δμ_s + W(q) | EF-raw (labels on/off) |
| **EF-raw** | raw VASP | none | L-raw; EF-corr (artefact on/off) |
| **EF-corr** | artefact-corrected (§C) | none | EF-raw |

- **Optional 7th/8th (user choice):** L-corr, to see how much of the labelled model's E_int residual is artefact. Not needed for the main readings.

## C. Artefact correction (fixed before any training)
- **Formula:** E_corr = E_VASP − Σ_slabs e_M(v), where
  - v = vacuum thickness in front of the slab, i.e. the gap D for stacks (both faces) and c − t_slab for isolated slabs;
  - e_M(v) is the production isolated-slab curve, E(v) − E(v = 69 Å), linearly interpolated (Al, Pt; 12 points each, v = 13.2–69 Å).
- **Scope:** bulk configurations get no correction. Rattled configurations use the unrattled geometry's v.
- **v < 13.2 Å** (stacks D2–12, contacts D1.0–1.5): the curve is not measured, so e_M is clamped at e_M(13.2). This is an assumption; real overlap dominates there (|E_int| 0.1–8 eV at D ≤ 6).
- **Error budget (known before training):**
  - The additive correction overshoots the measured Al|Pt remainder by 6–8 meV/cell at D15–25, so corrected E_int(D ≥ 15) ≈ −½QΔμ − 7 ± 2 meV/cell.
  - At D8–12 it is unknown (clamp).
  - Both numbers are reported with the results.

## D. Data and model (port of x17_step3.py; no change to the recipe)
- **Data:** the 245 converged C2 points (D30 stack dropped). Energies and forces come from the OUTCARs.
  - **Train:** rattled bulk, slab, stack D2–15 and contact sets, 90 %.
  - **Valid:** 10 % of those, seeded.
  - **Test:** ref stacks D12 (validation gap) and D18–25 (extrapolation, never trained) with their isolated slabs.
- **Labels:**
  - Q at ref stacks D6, 8, 10, 15 (from analyze_C2.py);
  - Δμ_s = Δμ_iso = 1.571 eV on the D15 stack;
  - W(q) from the D10-cell charged slabs (chg10), trained at q = −0.15, −0.05, 0, +0.05, +0.30 and held out at q = +0.15, as in Step 3.
- **Model:** X17-2, Step 3c recipe:
  - r_max 7.5 Å (cross-gap pairs only at D ≤ 6), K 18, w_lab 100, W_scale 0.1 eV;
  - schedule E0 231 / E1 100 epochs;
  - z = {Al, Pt}; E0s by least squares on the training set; avg_num_neighbors from the C2 training set.
- **Port checks (before any run, reported):**
  - (p1) parsed E/F equal OUTCAR to 1e-6 eV;
  - (p2) the label loss is 0 when the model outputs are replaced by the DFT values;
  - (p3) the W convention on one charged slab matches the B2 route (planar potential at centre + c/2, G = 0 dropped);
  - (p4) a smoke test with max_steps 50 for each mode.

## E. Oracles (Step 3 definitions; O3 changed because of the artefact)
- **O7:** test E MAE ≤ 2 meV/atom and F MAE ≤ 50 meV/Å. Raw energies for the raw runs, corrected for EF-corr.
- **O1:** Q within ±10 % at D18–25 (unlabelled). Also reported: ±5 % at all D.
- **O2:** Δμ_iso (vacuum route) within ±15 %. Also reported: ±5 %.
- **O4:** δ within ±0.5 Å at D12–25.
- **OW:** held-out W(+0.15) within 50 meV for Al and Pt.
- **O3 (E_int): reported only, not pass/fail,** against both raw VASP and corrected E_int with the §C error bar.

## F. Hypotheses and readings (written before running)
- **H-L:** L-raw passes O7, O1, O2, O4 and OW (both seeds). This is the clean positive result.
- **H-EF:** EF-raw passes O7 and fails O1 or O2.
- **Decomposition** (Q error at D15–25; E/F-only on raw vs corrected targets):
  - (d1) **non-identifiability:** EF-corr also fails O1 or O2, and its Q error differs from EF-raw by < 10 percentage points. C2 supports the PRL claim.
  - (d2) **artefact-driven:** EF-raw fails O1 or O2, EF-corr passes O1 and O2. C2 is not evidence for the claim; reported as such.
  - (d3) anything else, or a seed-to-seed spread larger than the raw-vs-corrected difference: inconclusive, reported.
- **If H-L fails:** report it. No retuning without a new pre-registration.

## G. Budget and placement
- **Compute:** GPU-server GPUs 3–7, 6 runs × ≈ 2–3 h ≈ 15 GPU-h, daytime-compatible (< 3 h each).
- **Port:** ≈ half a day.
- **PRL:** L-raw in SI S7 as the second-system positive result. The decomposition (d1/d2/d3) is reported in SI with the error budget. The main text stays pnictide-based.

## H. Decisions needed from the user
1. Approve the 3-run design (6 runs), or add L-corr (8 runs).
2. Approve the correction formula and clamping in §C as fixed in advance.
3. Approve the data split and label choice in §D.
