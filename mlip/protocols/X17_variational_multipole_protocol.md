# X17 — Variational multipole charge-equilibration MLIP (DRAFT 2026-10-23, for user review; NOT approved, nothing implemented or run)

User request (2026-10-23): "加物理约束我感觉可以…我希望我们的解法不是在hacking而是真正的通用物理" (i.e. "adding a physical constraint seems fine to me… I want our solution to be genuinely general physics, not hacking"); approval of step 1 ("好的", i.e. "OK").

## 1. Question (Rule 11)
- **What:** can a single learned energy functional E[q, p; R], whose minimiser at fixed electron number gives the atomic charges q and dipoles p, reproduce the constant-potential physics of metallic charged-layer stacks?
  - The targets are Q(g), δ(g), Δμ_iso and E_int(g) at all gaps, including gaps beyond the training range.
- **Why:**
  - X15 (MACE-SCF FixedPoint) learns correct charges and δ(D) (R1-allD) but wrong long-range energies. The charge map and the energy readout are separate, unconstrained functions (non-variational), and the energy readout extrapolates freely beyond D15 (EXPERIMENTS "(c)", fieldshift).
  - X13-K1 (kQEq, variational) has energy–charge consistency (E_int matches its own capacitor to ~2 %) but only nuclear monopoles, so δ is wrong (2.0 vs 4.0 Å) and Δμ is inflated (+44 %).
  - The basis test shows that Gaussian monopoles + dipoles (σ 1.5 Å) represent Q and δ(D).
  - X17 combines the two properties that each failed model had.
- **What it unlocks:** the first MLIP whose charges, Fermi-level alignment and long-range energies follow from one principle. That is Paper C's positive result, and it is general: nothing in it is specific to layered compounds.

## 2. Physics (why this is not a hack)
- In DFT the ground-state density minimises E[ρ] at fixed N; the Fermi level is μ = ∂E/∂N.
  - Equal Fermi levels of two internal conductors = stationarity of E with respect to moving charge between them. That is the constant-potential condition of Paper A.
- A coarse-grained version keeps this structure. The atomic multipoles (q_i, p_i) replace ρ, and the energy is expanded to second order around a reference:
  E[q,p] = E_loc(R) + Σ_i [ χ_i q_i + ½ η_i q_i² − e_i·p_i + ½ p_i·p_i / α_i ] + E_Coul[q, p]   (Gaussian multipoles, σ = 1.5 Å)
  - χ_i: electronegativity (scalar, l = 0); e_i: an intrinsic dipole drive (vector, l = 1), which carries the isolated layers' static surface dipoles that set Δμ_iso (X4).
  - η_i > 0: local hardness, the quantum capacitance; small for metallic sites. α_i > 0: atomic polarisability.
  - All four are equivariant functions of the local environment (MACE features, r_cut 5 Å).
- The multipoles are the constrained minimiser:
  ∂E/∂q_i = μ (one μ per system, total charge fixed), ∂E/∂p_i = 0.
  This is a linear system (H + J)·x = −b with one constraint row; J is the exact Gaussian-multipole Coulomb Hessian, and H is diagonal blocks of η_i and 1/α_i.
- **Consequences that are guaranteed by construction, not trained:**
  1. Fermi-level alignment (constant potential) between any internal conductors.
  2. Energy–charge consistency: at the stationary point, E_int follows from the same χ, η, e, α that fix the charges. Beyond the cutoff, the large-gap energy is a *prediction* (capacitor limit E_int = −QΔμ/2), not an extrapolation of a free function. X15 check: −E_Coul(model) already gives 75–90 % of DFT E_int at D ≥ 18 for La.
  3. Hellmann–Feynman forces: dE/dR at fixed (q,p), since ∂E/∂(q,p) = 0 (plus the constraint term). This needs no implicit differentiation and no SCF fallbacks.
  4. Linear solve, no fixed-point iteration: existence and uniqueness follow from H + J positive definite, which holds if η, α > 0 (enforced by softplus). This removes the nonexistence problem of the nonlinear FixedPoint update (X15 M1b).

## 3. Known limitation, stated now (generality)
- The second-order QEq form always equilibrates μ between fragments. At large separation it therefore transfers charge between *insulating* fragments too: the known QEq long-range charge-transfer error.
  - For Paper C this is exactly the constant-charge vs constant-potential distinction. The X17 form is correct for the metallic (constant-potential) case tested here, and incorrect for the constant-charge regime (LaZnAsO below crossover, molecules).
- The established general fix is ACKS2 (Verstraelen et al. 2013): bond-space/Kohn–Sham response terms that suppress charge flow through gapped regions.
- **Plan:** X17 phase A = the QEq form with multipoles, on the metallic stacks. Phase B (separate decision) = ACKS2-type extension, tested on LaZnAsO (X10). The limitation is reported, not hidden.

## 4. Implementation route (code read 2026-10-23)
- mace-scf already contains MACEQEq (`electrostatics/qeq.py`): learned χ (MACE readouts), constant or learned η, total-charge-constrained dense linear solve (AutogradHardness; Coulomb Hessian by autograd of GTOElectrostaticEnergy), energy = E_loc + Σχq + ½ηq² + E_Coul.
  - Monopoles only (source_feats = q).
- **Needed extension (estimated ~150–250 lines, as a subclass/launcher patch, no fork):**
  - (a) per-atom l = 1 readouts for e_i (equivariant 1o) and a positive α_i (0e, softplus);
  - (b) the solve extended to 4 components per atom, with the Coulomb Hessian from the same autograd route on source_feats [q, p] (GTOElectrostaticEnergy already supports density_max_l = 1, as used by MACE-SCF);
  - (c) η via softplus with a floor (metallic limit allowed but bounded);
  - (d) energy = E_loc + site terms + E_Coul at the solution;
  - (e) outputs density_coefficients in MACE-SCF layout, so the existing M2 losses, eval_r1.py and the oracles apply unchanged.
- **Unit tests before any training:**
  - (i) with p ≡ 0 and α → 0 the extension reproduces MACEQEq exactly;
  - (ii) the solution satisfies ∂E/∂q_i = μ (common) and ∂E/∂p_i = 0 to 1e-8;
  - (iii) forces by autograd equal finite differences;
  - (iv) cost per 28-graph batch (dense solve of up to 4·32 = 128 unknowns per graph).

## 5. Tests (same data, splits, labels and oracles as X15; one variable = the model class)
- **Step 1, fit test** (as the X15 fit test; 24 graphs, M2 + E on the labelled stacks/isolated layers, full batch, 1500 steps, seed 2026101902).
  - Pass:
    - δ ±0.3 Å at the 4 labelled D, Q 10 %, rise ≥ 70 %;
    - **and** E_int at the 4 labelled D within 10 %;
    - **and, by prediction, D18–30 E_int within 15 % (never trained)**.
  - Diagnostic to report: Δμ_model vs Δμ_iso.
- **Step 2, full training** (R1-allD recipe: all labelled triplets in every batch; E/F + M2). Oracles O1–O8 as X15.
- **Comparison table:** R0, R1, R1-allD, X13-K1, X17.

## 6. Pre-registered hypotheses
- H17-1: the fit test passes δ(D) and Q. Multipoles are available, as in the basis test.
- H17-2: E_int at D18–30 is within 15 % *without* those gaps in training; the variational structure carries it.
- H17-3: Δμ_model within 15 % of Δμ_iso (X13-K1 failed this through compensation by δ; dipoles should remove the compensation).
- Falsifiers:
  - H17-2 fails while H17-1 passes → a second-order functional is insufficient (e.g. a missing Q-dependent δ needs higher-order terms; Paper A shows δ(Q) is nonlinear on the cation side).
  - H17-1 fails → the l = 1 site terms are too restricted.

## 7. Budget
- Implementation + unit tests: ~1 day.
- Fit test: < 1 h on one L40S.
- Full training: ~1–1.5 days on one L40S. The dense solve is cheaper per SCF than the Anderson loop, but the batches are larger.
- No new DFT.

## 8. Decisions for the user
1. Approve the model form of §2 (in particular the intrinsic dipole drive e_i and positive α_i, η_i).
2. Approve implementing it as an extension of mace-scf's MACEQEq (§4), with the unit tests before any training.
3. Accept that phase A covers the constant-potential (metallic) regime only. ACKS2 is phase B, separately.
