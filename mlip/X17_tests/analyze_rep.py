"""Pre-registered verdict for the X17-3 Step 1 representability fits (rep/o{2,3}_s{1,2}.json)."""
import json, glob, sys
DRISE = {"LaFeAsO": 3.87 - 2.65, "CaFeAsF": 3.40 - 2.27}
for f in sorted(glob.glob((sys.argv[1] if len(sys.argv) > 1 else "rep") + "/o*_s?.json")):
    r = json.load(open(f)); ok = True; lines = []
    for comp, rows in r["eval"].items():
        R = {x["D"]: x for x in rows}
        dev = max(abs(R[D]["delta"] - R[D]["delta_dft"]) for D in (6, 8, 10, 15))
        rise = (R[15]["delta"] - R[6]["delta"]) / DRISE[comp]
        drift = max(R[D]["shape_drift_pz"] for D in (15, 18, 20, 25))
        c = dev <= 0.3 and rise >= 0.7 and drift > 1e-3; ok &= c
        lines.append(f"  {comp}: max|dδ| labelled {dev:.2f} Å, rise {rise:.0%}, drift pz D15-25 {drift:.1e}, "
                     f"δ D18/30 {R[18]['delta']:.2f}/{R[30]['delta']:.2f} (DFT {R[18]['delta_dft']}/{R[30]['delta_dft']}), "
                     f"Q/Qind D6..30 {min(x['Q_ratio'] for x in rows):.2f}-{max(x['Q_ratio'] for x in rows):.2f}, "
                     f"Δμ {R[30]['dmu']:.3f} (DFT {R[30]['dmu_dft']}) -> {'pass' if c else 'FAIL'}")
    print(f"{f}: order {r['order']} seed {r['seed']} final M2 {r['hist'][-1].get('m2', r['hist'][-1].get('rel_m2')):.4f} -> {'PASS' if ok else 'FAIL'}")
    print("\n".join(lines))
