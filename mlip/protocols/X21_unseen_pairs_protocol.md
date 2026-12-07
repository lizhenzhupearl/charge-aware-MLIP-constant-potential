# X21: layer combinations never seen together. Zero-shot prediction, then DFT. Protocol (2026-11-10, 22:50 SGT)

Status: user request 2026-11-10 ("我们直接测没见过的模块组合吧"). **No training.** Existing models are evaluated; the model numbers below were computed and written down BEFORE any DFT reference exists (`mlip/X17_tests/x21/predict.json`, `predict.log`).

## 1. Why
The claim after X20: E/F gives the capacitor, the levels W(q) of each subsystem give its state of charge, so a combination of known subsystems needs no label of its own. Tested so far only on the two trained pairs. This is the direct test of use: predict the charge transfer of a new combination without DFT for it.

## 2. Systems (built from the four trained layers; `dft/X21_unseen_pairs/make_inputs.py`)
Rigid layers from the parent compounds, common in-plane cell = mean of the parent cells (strain ±1.1…2.6 %), all gaps equal, g = 6.84, 9.34, 14.34 Å (the gaps of LaFeAsO at D = 10, 15, 25).
- **C (control): La4O4 | Fe4As4 taken from CaFeAsF.** Trained chemistry, but strained and with the foreign FeAs geometry. Separates "strain / geometry" from "new combination".
- **U1 (unseen pair): La4O4 | Ca4F4.** No structure in training contains La or O together with Ca or F.
- **U2 (unseen trilayer): La4O4 | Fe4As4 | Ca4F4.** Three subsystems in one cell; two donors compete for one acceptor.
- Limitation, stated: only four trained layers exist, so U1 and U2 are the only chemically new combinations available without new training. Gaps ≥ 6.8 Å only: short-range interactions between La4O4 and Ca4F4 were never trained.

## 3. DFT reference (HPC cluster, PBS only)
X2 settings unchanged (NM, PBE, ENCUT 700, KSPACING 0.15, LVHAR, CHGCAR). Per case: stack + each isolated layer in the same cell (30 single points). Read-out as in analyze_x4: Δρ = ρ_stack − Σ ρ_layers integrated between gap midplanes → charge of each layer; level of each isolated layer W = E_F − V_vac.

## 4. Model predictions written before the DFT (planar-integrated layer charge, e per cell)
Levels-only models (X20, r 7.5, seeds 1 / 2); labelled models (same seeds) agree within 0.004 e.

| case | g 6.84 | g 9.34 | g 14.34 |
|---|---|---|---|
| C: Q(La4O4) | +0.147 / +0.146 | +0.095 / +0.094 | +0.052 / +0.051 |
| U1: Q(La4O4) | +0.051 / +0.048 | +0.027 / +0.026 | +0.013 / +0.013 |
| U2: Q(La4O4) | +0.101 / +0.099 | +0.062 / +0.061 | +0.033 / +0.033 |
| U2: Q(Fe4As4) | −0.131 / −0.131 | −0.085 / −0.086 | −0.047 / −0.047 |
| U2: Q(Ca4F4) | +0.030 / +0.032 | +0.023 / +0.024 | +0.014 / +0.014 |

Model levels of the strained isolated layers (eV): La4O4 −3.40 / −3.42, Ca4F4 −3.76 / −3.76, Fe4As4 −5.01…−5.02; hence Δμ(U1) = 0.36 / 0.34 eV with La4O4 the donor.

E/F-only models (8 seeds, r 7.5), same cases: U1 Q(La4O4) at g 9.34 = +0.007, +0.010, +0.012, +0.014, +0.018, +0.002, −0.010, −0.006 (anchored: +0.026…+0.027); U2 Q(Ca4F4) at g 9.34 = +0.049…+0.061 for six seeds, −0.049, −0.058 for the two reversed seeds (anchored: +0.023…+0.024). The two families of models make different predictions by a factor 2–10; the DFT decides.

## 5. Hypotheses (thresholds fixed now)
- **H-U0 (levels of the strained layers):** |W_model − W_DFT| ≤ 50 meV for every isolated layer (levels-only models).
- **H-U1 (control):** Q(La4O4) within ±10 % of DFT at g = 9.34 and 14.34.
- **H-U2 (unseen pair):** direction correct; Q within ±20 % at g = 9.34 and 14.34. (Wider window because Δμ is only ≈ 0.35 eV: a 35 meV error in each level is already 20 %.)
- **H-U3 (trilayer):** all three layer charges have the correct sign; La4O4 and Fe4As4 within ±10 %, Ca4F4 within ±20 %, at g = 9.34 and 14.34.
- **H-U4 (contrast):** at least 6 of the 8 E/F-only models lie outside the H-U2 window and outside the H-U3 window for Q(Ca4F4).
- Reported without pass/fail: g = 6.84 (trained family reaches 0.90–0.93 there), E_int, Δμ from DFT levels against the capacitor identity.

## 6. Decision rule
- H-U0…H-U4 pass: KEEP as the demonstration of use (new combinations from known subsystems, no new labels); goes into the paper.
- H-U1 fails: strain / foreign geometry already breaks the model; U1 and U2 cannot be interpreted; reported as a limit (levels are not robust to 2 % strain).
- H-U1 passes, H-U2 or H-U3 fails: the scheme does not transfer to a new combination at the stated accuracy; reported as a negative result, and the transfer claim of the paper is restricted to what T-A showed.
- H-U4 fails (E/F-only models also right): the test does not discriminate; reported as such.
- No retraining, no change of thresholds after the DFT.

## 7. Budget
30 single points (16–24 atoms), ≈ 10–15 node-hours on the HPC cluster in 9 PBS jobs (project <PROJECT_ID>). Evaluation < 10 min.
