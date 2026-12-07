"""X15 R1b step 1b: mechanical analysis of the pre-registered fitability test (EXPERIMENTS "X15 — R1b step 1b
pre-registration"). Run on the GPU server in /path/to/repo/mlip/training/x15_train/r1b after all 9 jobs finished:
    /path/to/envs/macescf_gpu/bin/python analyze_step1b.py [step1b] [--allow-partial]
Inputs: step1b/fit_<kind>_<seed>.json from fit_test_r1b2.py (kind in linear/mlp/charge = (a)/(b)/(c); seeds
2026101902, 1, 2). Output: printed table + step1b/analysis_step1b.json + step1b/analysis_step1b.md.

Pre-registered rules applied here (verbatim logic, nothing tuned):
  * read-out = the final eval-mode pass (history[-1], step 1500): M2 loss, Q/Q_ind and delta_model vs delta_DFT at the
    4 labelled D; delta rise D6 -> D15 vs DFT (La 1.22, Ca 1.13 A); fallbacks (count, and the last step with one).
  * a RUN passes iff |delta_model - delta_DFT| <= 0.3 A at all 8 labelled stacks (4 D x 2 compounds) AND
    |Q/Q_ind - 1| <= 0.10 at all 8, AND it is not SCF-limited.
  * SCF-limited: a fallback in the last 500 steps (step >= 1000) -> its delta is not used for a pass (run = no pass).
  * a MODEL passes iff it passes in >= 2 of 3 seeds.
  * Criterion of the test: (b) passes AND (a) does not.
  * Conclusion rules for (c): (c) passes and (b) does not -> "the missing ingredient is the charge state";
    neither (b) nor (c) passes -> NOT that conclusion: "charge-state hypothesis unsupported at this fit budget,
    not ruled out in general"; (b) passes -> "R1b with (b) is justified (separate approval)".
"""
import json, os, sys

D_DIR = next((a for a in sys.argv[1:] if not a.startswith("--")), "step1b")
ALLOW_PARTIAL = "--allow-partial" in sys.argv
KINDS = [("linear", "(a) linear"), ("mlp", "(b) MLPNonLinearity"), ("charge", "(c) MLP + charge input")]
SEEDS = [2026101902, 1, 2]
TOL_D, TOL_Q, LAST_WINDOW = 0.3, 0.10, 500
DFT_RISE = {"LaFeAsO": 3.87 - 2.65, "CaFeAsF": 3.40 - 2.27}
STACKS = [f"{c}_D{d:02d}" for c in ("LaFeAsO", "CaFeAsF") for d in (6, 8, 10, 15)]


def load(kind, seed):
    f = os.path.join(D_DIR, f"fit_{kind}_{seed}.json")
    if not os.path.exists(f):
        return None
    return json.load(open(f))


def analyse_run(J):
    s = J["summary"]; fin = J["history"][-1]
    res = fin["res"]; nsteps = s["nsteps"]
    scf = J.get("scf", [])
    fb_steps = [r["step"] for r in scf if r.get("fallback")]
    last_fb = max(fb_steps) if fb_steps else None
    scf_limited = last_fb is not None and last_fb >= nsteps - LAST_WINDOW
    dev = {k: res[k]["delta_model"] - res[k]["delta_dft"] for k in STACKS}
    qr = {k: res[k]["Q_ratio"] for k in STACKS}
    rise = {c: res[f"{c}_D15"]["delta_model"] - res[f"{c}_D06"]["delta_model"] for c in DFT_RISE}
    ok_d = all(abs(v) <= TOL_D for v in dev.values())
    ok_q = all(abs(v - 1) <= TOL_Q for v in qr.values())
    return dict(final_step=fin["step"], nsteps=nsteps, m2_loss=fin["loss"],
                delta=dict((k, res[k]["delta_model"]) for k in STACKS), delta_dev=dev, Q_ratio=qr,
                delta_rise=rise, delta_rise_frac={c: rise[c] / DFT_RISE[c] for c in rise},
                max_abs_delta_dev=max(abs(v) for v in dev.values()), max_abs_Q_dev=max(abs(v - 1) for v in qr.values()),
                fallbacks=len(fb_steps), last_fallback_step=last_fb, scf_limited=scf_limited,
                scf_converged_frac=s.get("scf_converged_frac"), wall_s=s.get("wall_s"),
                delta_ok=ok_d, Q_ok=ok_q, run_pass=ok_d and ok_q and not scf_limited)


out = {"rules": dict(tol_delta_A=TOL_D, tol_Q=TOL_Q, scf_limited_window=LAST_WINDOW, model_pass="run passes in >= 2 of 3 seeds"),
       "runs": {}, "models": {}}
missing = []
for kind, label in KINDS:
    for seed in SEEDS:
        J = load(kind, seed)
        if J is None:
            missing.append(f"{kind}_{seed}"); continue
        out["runs"][f"{kind}_{seed}"] = analyse_run(J)
if missing and not ALLOW_PARTIAL:
    print("MISSING results (jobs still running or crashed):", missing)
    print("Check: ps -eo args | grep -v grep | grep '^/path/to/envs/macescf_gpu/bin/python fit_test_r1b2.py'")
    print("and the tails of step1b/fit_<kind>_<seed>.log. Re-run with --allow-partial to tabulate what exists (no verdict).")
    sys.exit(1)

lines = []
P = lambda x: lines.append(x) or print(x)
P(f"# X15 R1b step 1b — fitability test results ({D_DIR})\n")
P("Final eval-mode pass. delta in A (model / deviation from DFT); Q as Q/Q_ind; rise = delta(D15) - delta(D6), DFT La 1.22 / Ca 1.13 A.\n")
hdr = "| run | M2 loss | " + " | ".join(STACKS) + " | Q/Q_ind range | rise La / Ca (frac of DFT) | fallbacks (last step) | run pass |"
P(hdr); P("|" + "---|" * (hdr.count("|") - 1))
for kind, label in KINDS:
    for seed in SEEDS:
        r = out["runs"].get(f"{kind}_{seed}")
        if r is None:
            P(f"| {label} s{seed} | missing |" + " |" * (len(STACKS) + 4)); continue
        cells = " | ".join(f"{r['delta'][k]:.2f} ({r['delta_dev'][k]:+.2f})" for k in STACKS)
        qmin, qmax = min(r["Q_ratio"].values()), max(r["Q_ratio"].values())
        P(f"| {label} s{seed} | {r['m2_loss']:.3g} | {cells} | {qmin:.3f}–{qmax:.3f} | "
          f"{r['delta_rise']['LaFeAsO']:.2f} / {r['delta_rise']['CaFeAsF']:.2f} ({r['delta_rise_frac']['LaFeAsO']:.0%} / {r['delta_rise_frac']['CaFeAsF']:.0%}) | "
          f"{r['fallbacks']} ({r['last_fallback_step']}){' SCF-LIMITED' if r['scf_limited'] else ''} | {'PASS' if r['run_pass'] else 'no'} |")
P("\nDFT delta: " + ", ".join(f"{k} {v}" for k, v in zip(STACKS, [2.65, 3.16, 3.44, 3.87, 2.27, 2.78, 3.06, 3.40])))

for kind, label in KINDS:
    runs = [out["runs"][f"{kind}_{s}"] for s in SEEDS if f"{kind}_{s}" in out["runs"]]
    n_pass = sum(r["run_pass"] for r in runs)
    out["models"][kind] = dict(label=label, n_runs=len(runs), n_pass=n_pass, model_pass=(n_pass >= 2) if len(runs) == 3 else None)

if missing:
    P(f"\nPARTIAL ({len(missing)} runs missing: {missing}) — no verdict.")
else:
    a, b, c = (out["models"][k]["model_pass"] for k in ("linear", "mlp", "charge"))
    P("\n## Verdict (pre-registered rules, applied mechanically)")
    for k, _ in KINDS:
        m = out["models"][k]
        P(f"- {m['label']}: passes in {m['n_pass']}/3 seeds -> model {'PASSES' if m['model_pass'] else 'does not pass'}")
    crit = b and not a
    P(f"- Test criterion ((b) passes AND (a) does not): {'MET' if crit else 'NOT MET'}"
      + ("" if crit else f" [(a) {'passes' if a else 'fails'}, (b) {'passes' if b else 'fails'}]"))
    if b:
        concl = "(b) passes: R1b with MLPNonLinearity is justified (needs separate user approval)."
        if c:
            concl += " (c) also passes; no charge-state conclusion (b already sufficient)."
    elif c:
        concl = "(c) passes and (b) does not: the missing ingredient is the charge state."
    else:
        concl = ("Neither (b) nor (c) passes: NOT the conclusion that the charge state is the missing ingredient; "
                 "the charge-state hypothesis is unsupported at this fit budget, not ruled out in general.")
    if a:
        concl += " NOTE: (a) linear also passes -> the test does not discriminate the update forms."
    P(f"- Conclusion: {concl}")
    out["verdict"] = dict(a_pass=a, b_pass=b, c_pass=c, criterion_met=crit, conclusion=concl)
json.dump(out, open(os.path.join(D_DIR, "analysis_step1b.json"), "w"), indent=1)
open(os.path.join(D_DIR, "analysis_step1b.md"), "w").write("\n".join(lines) + "\n")
print(f"\nwritten {D_DIR}/analysis_step1b.json and .md")
