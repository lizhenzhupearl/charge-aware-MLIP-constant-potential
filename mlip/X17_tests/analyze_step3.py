"""Step 3 oracle table (protocol mlip/X17_step3_protocol.md §5-6), from step3/<run>/result.json, audit_<run>.json, wq_<run>.json."""
import json, os, sys
D0 = sys.argv[1] if len(sys.argv) > 1 else "step3"
RUNS = sys.argv[2].split(",") if len(sys.argv) > 2 else ["full_s1", "full_s2", "b1_s1", "efonly_s1"]
HELD = ["{c}_{l}_D+30.00_q+0.15".format(c=c, l=l) for c in ("LaFeAsO", "CaFeAsF") for l in ("cation", "anion")] + \
       ["LaFeAsO_cation_D+15.00_q+0.15", "LaFeAsO_cation_D+15.00_q-0.15"]
rows = {}
for r in RUNS:
    p = f"{D0}/{r}/result.json"
    if not os.path.exists(p): continue
    R = json.load(open(p)); t = R["test"]; ev = R["eval"]; o = {}
    o["O7"] = (t["E_mae_meV"] <= 2 and t["F_mae_meV"] <= 50, f"E {t['E_mae_meV']:.2f} / F {t['F_mae_meV']:.1f}")
    for comp, rs in ev.items():
        X = {x["D"]: x for x in rs}; k = comp[:2]
        q = [X[D]["Q_ratio"] for D in (18, 20, 25, 30)]; qa = [x["Q_ratio"] for x in rs]
        o[f"O1 {k}"] = (all(abs(v - 1) <= 0.10 for v in q), f"{min(q):.3f}-{max(q):.3f} (all D {min(qa):.3f}-{max(qa):.3f}, ±5%: {all(abs(v - 1) <= 0.05 for v in qa)})")
        dm = X[30]["dmu"] / X[30]["dmu_dft"] - 1
        o[f"O2 {k}"] = (abs(dm) <= 0.15, f"{X[30]['dmu']:.3f} ({100 * dm:+.1f} %; ±5%: {abs(dm) <= 0.05})")
        e3 = [(X[D]["Eint"] - X[D]["Eint_dft"]) / abs(X[D]["Eint_dft"]) for D in (12, 15, 18, 20, 25, 30)]
        o[f"O3 {k}"] = (all(abs(v) <= 0.10 for v in e3), " ".join(f"{100 * v:+.0f}" for v in e3) + " %")
        e3s = [(X[D]["Eint"] - X[D]["Eint_dft"]) / abs(X[D]["Eint_dft"]) for D in (6, 8, 10)]
        o[f"O3s {k}"] = (all(abs(v) <= 0.20 for v in e3s), " ".join(f"{100 * v:+.0f}" for v in e3s) + " %")
        d4 = [X[D]["delta"] - X[D]["delta_dft"] for D in (12, 18, 20, 25, 30)]
        d6 = [X[D]["delta"] - X[D]["delta_dft"] for D in (6, 8, 10, 12)]
        o[f"O4 {k}"] = (all(abs(v) <= 0.5 for v in d4), f"max|dδ| {max(map(abs, d4)):.2f} Å (D6-12 ±0.3: {all(abs(v) <= 0.3 for v in d6)}, max {max(map(abs, d6)):.2f})")
    if os.path.exists(f"{D0}/wq_{r}.json"):
        W = {x["tag"]: x for x in json.load(open(f"{D0}/wq_{r}.json"))}
        hr = [W[h]["res"] for h in HELD if h in W]; tr = [x["res"] for t_, x in W.items() if t_ not in HELD and "D+30.00" in t_ and "q-0.30" not in t_]
        o["OW"] = (all(abs(v) <= 0.05 for v in hr), f"held-out max|res| {1000 * max(map(abs, hr)):.0f} meV; trained max {1000 * max(map(abs, tr)):.0f} meV")
    if os.path.exists(f"{D0}/audit_{r}.json"):
        A = list(json.load(open(f"{D0}/audit_{r}.json")).values())[0]
        o["site share"] = (None, " ".join(f"{c[:2]} D6 {100 * {x['D']: x for x in rs_}[6]['site_frac']:.0f}% D30 {100 * {x['D']: x for x in rs_}[30]['site_frac']:.0f}%" for c, rs_ in A.items()))
    rows[r] = o
keys = list(dict.fromkeys(k for o in rows.values() for k in o))
for k in keys:
    print(f"{k:10s} | " + " | ".join(f"{r}: {('PASS' if rows[r][k][0] else 'FAIL') if rows[r].get(k, (None,))[0] is not None else ''} {rows[r].get(k, (None, '-'))[1]}" for r in rows))
