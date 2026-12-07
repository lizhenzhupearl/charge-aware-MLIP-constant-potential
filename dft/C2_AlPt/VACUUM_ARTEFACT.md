# VASP slab total energy depends on vacuum thickness out to ~60 Å (found 2026-10-28)

Full chronology: EXPERIMENTS.md, sections "C2 DFT checks: RESULT" to "C2 round 5: RESULT".

## Symptom
- **Al(111) | gap D | Pt(111) stacks** (5-layer slabs, 2×2 cell, two equal gaps):
  - For D ≥ 8, E_int = E(stack) − E(Al) − E(Pt) is only about half of the two-plate value −½QΔμ.
  - The remainder is +9 to +15 meV/cell.
- **Density/potential quantities are fine:** the capacitor identity Q(g−δ)/2ε0A = Δμ holds within 1.1 %.

## What it is
- A neutral, dipole-free slab's VASP total energy depends on the vacuum in front of it out to ~60 Å.
- Energy relative to 69 Å of vacuum:

  | vacuum (Å) | 13 | 15 | 25 | 39 | 59 |
  |---|---|---|---|---|---|
  | Al (meV/cell) | +3.1 | +2.7 | +1.3 | +0.1 | 0.0 |
  | Pt (meV/cell) | +25.6 | +22.8 | +15.0 | +5.9 | +0.3 |

- **Same-metal stacks** (Δμ = 0, Q = 0, E_int must be 0): Pt|Pt gives +32.9 / +28.8 meV and Al|Al +5.2 / +2.5 meV at D15 / D25.
- **Scale:** ~0.9 meV/Å² (~14 mJ/m², < 1 % of the Pt surface energy). Invisible by surface-science convergence standards; it matters only at meV/cell resolution.

## Not the cause (VASP, one variable each)
- **Sampling:** smearing (σ 0.10 → 0.05; F vs E0); k-mesh (KSPACING 0.10 → 0.08; smooth across k_z-count changes).
- **Basis and grids:** ENCUT 400 → 600; ADDGRID.
- **Functional:** PBE → LDA.
- **Geometry and spin:** dipole/field in vacuum (≤ 0.06 meV/Å, V flat to 0.4 meV); Pt magnetism (irrelevant: cancels in E_int).

## Decisive control
- **Setup:** Quantum ESPRESSO 7.4, SG15 ONCV norm-conserving Pt, same geometry, PBE, MP 0.10 eV, 13×13×1.
- **Result:** E(vac 15.3) − E(vac 59.3) = −0.02 meV (60 Ry) and +0.04 meV (80 Ry), vs VASP +22.5 meV.
- **Conclusion:** not intrinsic to PBE. It is a VASP/PAW-specific artefact.

## VASP-specific, not PAW-generic (round 6)
- QE with pslibrary PAW Pt: −0.007 / +0.015 meV (70 / 50 Ry).
- VASP Pt_pv: +33.0 meV.
- VASP with LASPH off: +22.5 meV.
- The artefact belongs to VASP (6.4.3 build on the HPC cluster), with either Pt PAW dataset. The mechanism inside VASP is unknown (IDEAS §27).

## Pnictides
- X4 isolated layers vary by ≤ 0.85 meV/cell over c = 14.5–38.7 Å, which is negligible.

## Open
- **VASP-specific or PAW-generic?** Answered: VASP-specific (see above).
- **Proposed separation:**
  - QE with a PAW Pt dataset (pslibrary): code fixed, method changed.
  - VASP with Pt_pv / LASPH off: code fixed, dataset changed.
- **Consequence:** VASP E_int at large separation (meV/cell level) is unreliable for heavy-element slabs. Q, Δμ and W(q) labels are unaffected.
