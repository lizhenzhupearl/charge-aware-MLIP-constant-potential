# X15 R1b step 1b — fitability test results (step1b)

Final eval-mode pass. delta in A (model / deviation from DFT); Q as Q/Q_ind; rise = delta(D15) - delta(D6), DFT La 1.22 / Ca 1.13 A.

| run | M2 loss | LaFeAsO_D06 | LaFeAsO_D08 | LaFeAsO_D10 | LaFeAsO_D15 | CaFeAsF_D06 | CaFeAsF_D08 | CaFeAsF_D10 | CaFeAsF_D15 | Q/Q_ind range | rise La / Ca (frac of DFT) | fallbacks (last step) | run pass |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| (a) linear s2026101902 | 0.00173 | 2.64 (-0.01) | 3.17 (+0.01) | 3.50 (+0.06) | 3.72 (-0.15) | 2.28 (+0.01) | 2.76 (-0.02) | 3.08 (+0.02) | 3.34 (-0.06) | 0.994–1.011 | 1.08 / 1.05 (89% / 93%) | 0 (None) | PASS |
| (a) linear s1 | 0.436 | 2.65 (-0.00) | 3.20 (+0.04) | 3.50 (+0.06) | 3.69 (-0.18) | 2.45 (+0.18) | 2.79 (+0.01) | 3.01 (-0.05) | 3.23 (-0.17) | 0.983–1.205 | 1.04 / 0.78 (85% / 69%) | 4 (1290) SCF-LIMITED | no |
| (a) linear s2 | 0.969 | 2.61 (-0.04) | 2.62 (-0.54) | 2.80 (-0.64) | 3.80 (-0.07) | 2.36 (+0.09) | 2.24 (-0.54) | 2.24 (-0.82) | 2.87 (-0.53) | 0.866–1.223 | 1.19 / 0.52 (97% / 46%) | 183 (1499) SCF-LIMITED | no |
| (b) MLPNonLinearity s2026101902 | 1.39e-05 | 2.65 (-0.00) | 3.16 (+0.00) | 3.44 (+0.00) | 3.87 (-0.00) | 2.27 (-0.00) | 2.78 (-0.00) | 3.06 (+0.00) | 3.40 (-0.00) | 0.999–1.001 | 1.22 / 1.13 (100% / 100%) | 1434 (1499) SCF-LIMITED | no |
| (b) MLPNonLinearity s1 | 1.75e-05 | 2.65 (+0.00) | 3.15 (-0.01) | 3.45 (+0.01) | 3.87 (-0.00) | 2.27 (-0.00) | 2.78 (+0.00) | 3.06 (-0.00) | 3.40 (+0.00) | 0.999–1.001 | 1.21 / 1.13 (100% / 100%) | 1189 (1499) SCF-LIMITED | no |
| (b) MLPNonLinearity s2 | 0.000348 | 2.65 (+0.00) | 3.15 (-0.01) | 3.45 (+0.01) | 3.87 (-0.00) | 2.30 (+0.03) | 2.71 (-0.07) | 3.10 (+0.04) | 3.40 (+0.00) | 0.995–1.007 | 1.21 / 1.11 (100% / 98%) | 1488 (1499) SCF-LIMITED | no |
| (c) MLP + charge input s2026101902 | 0.000964 | 2.69 (+0.04) | 3.11 (-0.05) | 3.46 (+0.02) | 3.84 (-0.03) | 2.26 (-0.01) | 2.77 (-0.01) | 3.06 (-0.00) | 3.46 (+0.06) | 0.991–1.008 | 1.15 / 1.21 (95% / 107%) | 242 (1499) SCF-LIMITED | no |
| (c) MLP + charge input s1 | 0.000281 | 2.66 (+0.01) | 3.14 (-0.02) | 3.44 (+0.00) | 3.88 (+0.01) | 2.28 (+0.01) | 2.74 (-0.04) | 3.10 (+0.04) | 3.40 (-0.00) | 0.995–1.003 | 1.22 / 1.12 (100% / 99%) | 1462 (1499) SCF-LIMITED | no |
| (c) MLP + charge input s2 | 0.00022 | 2.65 (+0.00) | 3.15 (-0.01) | 3.46 (+0.02) | 3.87 (-0.00) | 2.27 (-0.00) | 2.79 (+0.01) | 3.05 (-0.01) | 3.40 (-0.00) | 0.999–1.002 | 1.22 / 1.13 (100% / 100%) | 1486 (1499) SCF-LIMITED | no |

DFT delta: LaFeAsO_D06 2.65, LaFeAsO_D08 3.16, LaFeAsO_D10 3.44, LaFeAsO_D15 3.87, CaFeAsF_D06 2.27, CaFeAsF_D08 2.78, CaFeAsF_D10 3.06, CaFeAsF_D15 3.4

## Verdict (pre-registered rules, applied mechanically)
- (a) linear: passes in 1/3 seeds -> model does not pass
- (b) MLPNonLinearity: passes in 0/3 seeds -> model does not pass
- (c) MLP + charge input: passes in 0/3 seeds -> model does not pass
- Test criterion ((b) passes AND (a) does not): NOT MET [(a) fails, (b) fails]
- Conclusion: Neither (b) nor (c) passes: NOT the conclusion that the charge state is the missing ingredient; the charge-state hypothesis is unsupported at this fit budget, not ruled out in general.
