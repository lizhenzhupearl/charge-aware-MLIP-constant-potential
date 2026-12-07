"""Analyse controls a1/a2 against the fit-test baseline (all linear, seed 2026101902). Run in x15_train/r1b.
Pass (pre-registered): delta within +-0.3 A at the 4 labelled D, Q within 10 %, rise D6->D15 >= 70 % of DFT."""
import json

RUNS = [("baseline (full, lr 0.01)", "step1b/fit_linear_2026101902.json"),
        ("a1 triplet batch, lr 0.01", "ctrl_a12/fit_a1_triplet.json"),
        ("a2 full batch, R1 LR", "ctrl_a12/fit_a2_lr.json")]
DFT_RISE = {"LaFeAsO": 1.22, "CaFeAsF": 1.13}
TAGS = [f"{c}_D{D:02d}" for c in ("LaFeAsO", "CaFeAsF") for D in (6, 8, 10, 15)]
out = {}
for name, path in RUNS:
    d = json.load(open(path))
    fin = d["history"][-1]["res"]
    dev = {k: fin[k]["delta_model"] - fin[k]["delta_dft"] for k in TAGS}
    qr = [fin[k]["Q_ratio"] for k in TAGS]
    rise = {c: fin[f"{c}_D15"]["delta_model"] - fin[f"{c}_D06"]["delta_model"] for c in DFT_RISE}
    last = d["scf"][-500:]
    st = {}
    for r in last:
        st[r["status"]] = st.get(r["status"], 0) + 1
    fb_last = sum(1 for r in last if r["fallback"])
    ok = (max(abs(v) for v in dev.values()) <= 0.3 and max(abs(q - 1) for q in qr) <= 0.10
          and all(rise[c] / DFT_RISE[c] >= 0.70 for c in DFT_RISE))
    out[name] = dict(loss=d["history"][-1]["loss"], dev=dev, q=(min(qr), max(qr)), rise=rise, scf_last500=st,
                     fallbacks_last500=fb_last, passed=ok)
    print(f"== {name}: final M2 loss {d['history'][-1]['loss']:.3g}  PASS={ok}  (fallbacks in last 500: {fb_last}; SCF {st})")
    print("   delta model (dev): " + "  ".join(f"{k.replace('_D', ' D')}: {fin[k]['delta_model']:.2f} ({dev[k]:+.2f})" for k in TAGS))
    print(f"   Q/Q_ind {min(qr):.3f}-{max(qr):.3f}; rise La {rise['LaFeAsO']:.2f} ({rise['LaFeAsO'] / 1.22:.0%}), "
          f"Ca {rise['CaFeAsF']:.2f} ({rise['CaFeAsF'] / 1.13:.0%})")
    traj = [(h["step"], round(h["loss"], 4),
             round(h["res"]["LaFeAsO_D15"]["delta_model"] - h["res"]["LaFeAsO_D06"]["delta_model"], 2))
            for h in d["history"] if h["step"] in (100, 300, 500, 700, 1000, 1100, 1300, 1500)]
    print("   (step, loss, La rise):", traj)
json.dump(out, open("ctrl_a12/analysis_a12.json", "w"), indent=1)
