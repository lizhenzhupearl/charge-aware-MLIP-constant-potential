"""PRL Fig. 2, v7 (2026-11-12): v6 plus a fourth row, the small-separation analysis of fig4_v1 (panels l-o; user: "再加一行").
Writes fig2_v7_three_supervisions.* only.
PRL Fig. 2, v6 (2026-11-12): v5 plus a third row, the interaction energy E_int(D) of the three models against DFT
(panels h-k; user: "先放进去图2的最下面"). Writes fig2_v6_three_supervisions.* only. Header of v5 follows.
PRL v5 figures (2026-11-12). New output names only (fig*_v5_*); earlier figure files are not touched.
Style after Song et al., PRL 137, 168001, Fig. 1 (user's request): DFT as crosses (training / held out), models as open markers with dashed lines.
All charges are planar-integrated to the gap midplanes. Saved JSON files only; nothing is recomputed.
  fig2_v5_three_supervisions.pdf   (a-c) Q(D) in e per cell; (d,e) mu(q) of the isolated [LaO] and [FeAs] layers; (f) |Q|/Q_DFT held out; (g) dmu/dmu_DFT.
  fig3_v5_unseen.pdf               fig3_v4 with the v5 colours and markers.
Training gaps: D = 6, 8, 10, 15 A. Held out: D = 12 A (validation: never trained on, seen by the LR scheduler) and D >= 18 A.
Level labels: q = -0.15, -0.05, 0, +0.05, +0.30 e; held out: q = +0.15 e. q = -0.30 e excluded (electrons leave the layer, SI S3)."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["pdf.fonttype"] = 42      # TrueType text: stays editable in Illustrator / Inkscape
plt.rcParams["svg.fonttype"] = "none"

H = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(H, "..", "..", "..")
X = os.path.join(R, "mlip", "X17_tests")
PE = os.path.join(X, "planar_eval")
# Style after the user's own plotting habits (2026-11-11): Arial, bold text, full black frame with heavy lines.
plt.rcParams.update({"font.size": 8.5, "font.family": "Arial", "font.weight": "bold", "axes.labelweight": "bold", "axes.titleweight": "bold",
                     "axes.linewidth": 1.3, "xtick.major.width": 1.3, "ytick.major.width": 1.3, "xtick.major.size": 3.5, "ytick.major.size": 3.5,
                     "axes.spines.top": True, "axes.spines.right": True, "axes.edgecolor": "black", "legend.frameon": False,
                     "mathtext.fontset": "custom", "mathtext.rm": "Arial:bold", "mathtext.it": "Arial:bold:italic", "mathtext.bf": "Arial:bold"})
LEV, EFO, QAT, DFT, GREY = "#E0301E", "#7A8494", "#8C4A9E", "#1B2A41", "#8A94A6"
DTR, DTE = "#1418D8", "#2CCFC9"
SEEDS = ["2026101902", "2026102401"]


def load(p):
    return json.load(open(p))


def dip(path):
    out = {}
    for k, rows in load(os.path.join(PE, path)).items():
        k = k.replace("/final_ema_state.pt", "").replace("../x17c2/", "")
        out[k] = {}
        for r in rows: out[k].setdefault(r["comp"], {})[r["D"]] = r
    return out


def save(fig, name):
    assert "_v7_" in name
    for ext in ("png", "pdf"): fig.savefig(os.path.join(H, f"{name}.{ext}"), dpi=300)


def label(axs, letters, x=-0.22):
    for a_, l in zip(axs, letters): a_.text(x, 1.03, f"({l})", transform=a_.transAxes, fontsize=9, fontweight="bold")


# ------------------------------------------------------------------ Fig 2: three supervisions
P = {}
for f in ("dip_old_r75.json", "dip_s3_pn.json", "dip_old_c2.json", "dip_s2_c2.json", "x19x20/dip_pn.json", "x19x20/dip_c2.json",
          "x18c/dip_pn.json", "x18c/dip_c2.json"): P.update(dip(f))
S3 = [f"step3e/efonly_r75_s20261110{i}" for i in range(11, 17)]
S2 = [f"EF-raw_s202611100{i}" for i in range(1, 7)]
RUNS = {"pn": {"efo": ["step3c/efonly_r75", "step3d/efonly_r75_s2"] + S3, "qat": [f"x18c/C-pn_s{s}" for s in SEEDS], "lev": [f"x20/W-pn_s{s}" for s in SEEDS]},
        "c2": {"efo": [f"EF-raw_s{s}" for s in SEEDS] + S2, "qat": [f"x18c/C-c2_s{s}" for s in SEEDS], "lev": [f"x20/W-c2_s{s}" for s in SEEDS]}}
NAME = {"efo": "E/F only", "qat": "q-MLIP", "lev": "μ-MLIP"}
COL = {"efo": EFO, "qat": QAT, "lev": LEV}
ST = {"efo": dict(color=EFO, marker="D", ms=3.4, lw=0.8, ls="--", mfc="none", mew=0.9, zorder=2),
      "qat": dict(color=QAT, marker="s", ms=3.6, lw=1.0, ls="--", mfc="none", mew=1.0, zorder=3),
      "lev": dict(color=LEV, marker="o", ms=4.8, lw=1.1, ls="--", mfc="none", mew=1.1, zorder=4)}
XTR = dict(ls="none", marker="x", ms=4.6, mew=1.5, color=DTR, zorder=6); XTE = dict(XTR, color=DTE)
RES = {("pn", "efo"): [load(os.path.join(X, p, "result.json")) for p in RUNS["pn"]["efo"][:2]],
       ("pn", "qat"): [load(os.path.join(PE, "x18c", f"result_C-pn_s{s}.json")) for s in SEEDS],
       ("pn", "lev"): [load(os.path.join(PE, "x19x20", f"result_W-pn_s{s}.json")) for s in SEEDS],
       ("c2", "efo"): [load(os.path.join(X, "c2", p, "result.json")) for p in RUNS["c2"]["efo"]],
       ("c2", "qat"): [load(os.path.join(PE, "x18c", f"result_C-c2_s{s}.json")) for s in SEEDS],
       ("c2", "lev"): [load(os.path.join(PE, "x19x20", f"result_W-c2_s{s}.json")) for s in SEEDS]}
TRAIN_D = {6, 8, 10, 15}; TRAIN_Q = {-0.15, -0.05, 0.0, 0.05, 0.30}
fig = plt.figure(figsize=(7.0, 8.4))
gt = fig.add_gridspec(1, 3, left=0.085, right=0.985, top=0.946, bottom=0.792, wspace=0.27)
gb = fig.add_gridspec(1, 4, left=0.085, right=0.985, top=0.722, bottom=0.556, wspace=0.52)
gc = fig.add_gridspec(1, 4, left=0.085, right=0.985, top=0.486, bottom=0.326, wspace=0.52)
gd = fig.add_gridspec(1, 4, left=0.085, right=0.985, top=0.256, bottom=0.052, wspace=0.52)
axt = [fig.add_subplot(gt[0, i]) for i in range(3)]; axb = [fig.add_subplot(gb[0, i]) for i in range(4)]; axc = [fig.add_subplot(gc[0, i]) for i in range(4)]; axd = [fig.add_subplot(gd[0, i]) for i in range(4)]
# (a-c) Q(D), absolute
for a, (comp, sysk, title) in zip(axt, (("LaFeAsO", "pn", "La–O | Fe–As"), ("CaFeAsF", "pn", "Ca–F | Fe–As"), ("AlPt", "c2", "Al | Pt"))):
    a.axhline(0, color=GREY, lw=0.6)
    for k in ("efo", "qat", "lev"):
        for s, p in enumerate(RUNS[sysk][k]):
            rows = P[p][comp]; ds = sorted(rows)
            a.plot(ds, [rows[d]["Q_planar"] for d in ds], label=NAME[k] if s == 0 else None, **ST[k])
    rows = P[RUNS[sysk]["lev"][0]][comp]; ds = sorted(rows)
    tr = [d for d in ds if d in TRAIN_D]; te = [d for d in ds if d not in TRAIN_D]
    a.plot(tr, [rows[d]["Q_dft"] for d in tr], label="DFT, training", **XTR)
    a.plot(te, [rows[d]["Q_dft"] for d in te], label="DFT, held out", **XTE)
    a.text(0.96, 0.94, title, transform=a.transAxes, ha="right", va="top", fontsize=8.5)
    a.set_xlabel("D (Å)"); a.set_xlim(4.5, 31.5 if sysk == "pn" else 26.5)
axt[0].set_ylabel("Q (e per cell)")
HL = axt[0].get_legend_handles_labels()
# (d,e) chemical-potential levels of the isolated layers of LaFeAsO (D = 30 A cell)
WQ = {"efo": [os.path.join(X, "step3c", "wq_efonly_r75.json"), os.path.join(X, "step3d", "wq_efonly_r75_s2.json")],
      "qat": [os.path.join(PE, "x18c", f"wq_C-pn_s{s}.json") for s in SEEDS], "lev": [os.path.join(PE, "x19x20", f"wq_W-pn_s{s}.json") for s in SEEDS]}
def levels(path, layer):
    r = [x for x in load(path) if x["comp"] == "LaFeAsO" and x["layer"] == layer and x["D"] == "D+30.00" and x["q"] > -0.2]
    return sorted(r, key=lambda x: x["q"])
for a, (layer, title) in zip(axb[:2], (("cation", "[LaO] layer"), ("anion", "[FeAs] layer"))):
    for k in ("efo", "qat", "lev"):
        for p in WQ[k]:
            r = levels(p, layer); a.plot([x["q"] for x in r], [x["W_model"] for x in r], **ST[k])
    r = levels(WQ["lev"][0], layer)
    tr = [x for x in r if round(x["q"], 2) in TRAIN_Q]; te = [x for x in r if round(x["q"], 2) not in TRAIN_Q]
    assert [round(x["q"], 2) for x in te] == [0.15]
    a.plot([x["q"] for x in tr], [x["W_dft"] for x in tr], **XTR); a.plot([x["q"] for x in te], [x["W_dft"] for x in te], **XTE)
    a.text(0.95, 0.94, title, transform=a.transAxes, ha="right", va="top", fontsize=8); a.set_xlabel("q (e per cell)"); a.set_xticks([-0.1, 0.1, 0.3])
axb[0].set_ylabel("μ(q) (eV)")
# (f) |Q|/Q_DFT over the held-out gaps D >= 18 A
a = axb[2]; a.axhline(1, color=DFT, lw=0.8); a.axhspan(0.95, 1.05, color=GREY, alpha=0.18, lw=0)
x0 = 0; ticks = []
for comp, sysk, short in (("LaFeAsO", "pn", "La"), ("CaFeAsF", "pn", "Ca"), ("AlPt", "c2", "Al|Pt")):
    for i, k in enumerate(("efo", "qat", "lev")):
        v = []
        for p in RUNS[sysk][k]:
            rows = P[p][comp]; v += [rows[d]["Q_planar"] / rows[d]["Q_dft"] for d in sorted(rows) if d >= 18]
        v = np.abs(np.array(v)); x = x0 + i * 0.25
        a.plot([x, x], [v.min(), v.max()], color=COL[k], lw=3.2, solid_capstyle="butt")
    ticks.append((x0 + 0.25, short)); x0 += 1
a.set_xticks([t[0] for t in ticks]); a.set_xticklabels([t[1] for t in ticks], fontsize=7.5); a.set_ylabel("|Q| / Q$_{DFT}$, D ≥ 18 Å"); a.set_xlim(-0.3, 2.8)
# (g) dmu / dmu_DFT
a = axb[3]; a.axhline(1, color=DFT, lw=0.8); a.axhline(0, color=GREY, lw=0.6); a.axhspan(0.95, 1.05, color=GREY, alpha=0.18, lw=0)
x0 = 0
for comp, sysk, short in (("LaFeAsO", "pn", "La"), ("CaFeAsF", "pn", "Ca"), ("AlPt", "c2", "Al|Pt")):
    for i, k in enumerate(("efo", "qat", "lev")):
        v = np.array([r["eval"][comp][-1]["dmu"] / r["eval"][comp][-1]["dmu_dft"] for r in RES[(sysk, k)]])
        a.plot(x0 + i * 0.25 + np.linspace(-0.07, 0.07, len(v)), v, ls="none", marker=ST[k]["marker"], ms=3.6, mfc="none", mew=1.0, color=COL[k], zorder=3)
    x0 += 1
a.set_xticks([t[0] for t in ticks]); a.set_xticklabels([t[1] for t in ticks], fontsize=7.5); a.set_ylabel("Δμ / Δμ$_{DFT}$"); a.set_xlim(-0.3, 2.8)
# (h-k) interaction energy: stack minus isolated layers, meV per cell
EPN = {"efo": [os.path.join(X, p, "result.json") for p in RUNS["pn"]["efo"][:2]], "qat": [os.path.join(PE, "x18c", f"result_C-pn_s{s}.json") for s in SEEDS],
       "lev": [os.path.join(PE, "x19x20", f"result_W-pn_s{s}.json") for s in SEEDS]}
for a, comp, title in ((axc[0], "LaFeAsO", "La–O | Fe–As"), (axc[1], "CaFeAsF", "Ca–F | Fe–As")):
    for k in ("efo", "qat", "lev"):
        for f in EPN[k]:
            ev = load(f)["eval"][comp]; a.plot([e["D"] for e in ev], [-e["Eint"] for e in ev], **ST[k])
    ev = load(EPN["lev"][0])["eval"][comp]
    a.plot([e["D"] for e in ev if e["D"] in TRAIN_D], [-e["Eint_dft"] for e in ev if e["D"] in TRAIN_D], **XTR)
    a.plot([e["D"] for e in ev if e["D"] not in TRAIN_D], [-e["Eint_dft"] for e in ev if e["D"] not in TRAIN_D], **XTE)
    a.set_yscale("log"); a.set_xlabel("D (Å)"); a.text(0.95, 0.94, title, transform=a.transAxes, ha="right", va="top", fontsize=7.5); a.set_xlim(4.5, 31.5)
axc[0].set_ylabel("−E$_{int}$ (meV per cell)")
a = axc[2]
for k in ("efo", "qat", "lev"):
    for r in RES[("c2", k)]:
        if r["test"]["E_mae_meV"] > 2: continue
        ev = r["eval"]["AlPt"]; a.plot([e["D"] for e in ev], [-e["Eint"] for e in ev], **ST[k])
ev = RES[("c2", "lev")][0]["eval"]["AlPt"]; Dc = [e["D"] for e in ev]
a.fill_between(Dc, [-e["Eint_dft_raw"] for e in ev], [-e["Eint_dft_corr"] for e in ev], color=GREY, alpha=0.3, lw=0, zorder=1, label="DFT E$_{int}$ (band)")
a.plot(Dc, [-e["ct_dft"] for e in ev], ls="none", marker="+", ms=6, mew=1.5, color=DTR, zorder=6, label="DFT, ½QΔμ")
a.set_yscale("log"); a.set_ylim(3, 600); a.set_xlabel("D (Å)"); a.text(0.95, 0.94, "Al | Pt", transform=a.transAxes, ha="right", va="top", fontsize=7.5); a.set_xlim(4.5, 26.5)
a.legend(fontsize=5.6, loc="lower left", handlelength=1.3, borderaxespad=0.2, bbox_to_anchor=(0.1, 0.0))
a = axc[3]; a.axhline(1, color=DFT, lw=0.8); a.axhspan(0.9, 1.1, color=GREY, alpha=0.18, lw=0)
for jj, comp in enumerate(("LaFeAsO", "CaFeAsF")):
    for i, k in enumerate(("efo", "qat", "lev")):
        v = [e["Eint"] / e["Eint_dft"] for f in EPN[k] for e in load(f)["eval"][comp] if e["D"] >= 18]
        a.plot([jj + 0.25 * i] * 2, [min(v), max(v)], color=COL[k], lw=3.2, solid_capstyle="butt"); print("Eint ratio D>=18", comp, k, round(min(v), 2), round(max(v), 2))
a.set_xticks([0.25, 1.25]); a.set_xticklabels(["La", "Ca"], fontsize=7.5); a.set_xlim(-0.3, 1.8); a.set_ylabel("E$_{int}$ / DFT, D ≥ 18 Å")
for a_, l in zip(axc, "hijk"): a_.text(-0.42, 1.04, f"({l})", transform=a_.transAxes, fontsize=9)
# (l-o) small separations (X25, X25b): midplane charge and interlayer dipole against the gap g = g0 + D/2
X25 = os.path.join(R, "dft", "X25_small_gap"); G0 = {"LaFeAsO": 1.84, "CaFeAsF": 1.56}; TR4 = {0, 2, 6, 8, 10, 15}
M25 = load(os.path.join(X25, "x25_models.json")); DF25 = load(os.path.join(X25, "x25_dft.json")); DP25 = load(os.path.join(X25, "x25_dipole.json"))
kind = lambda k: "lev" if "W-pn" in k else "qat" if "C-pn" in k else "efo"
for a, comp, title in ((axd[0], "LaFeAsO", "La–O | Fe–As"), (axd[1], "CaFeAsF", "Ca–F | Fe–As")):
    qd = {}
    for k, rows in M25.items():
        key = k.replace("/final_ema_state.pt", ""); pts = {r["D"]: r["Q_planar"] for r in rows if r["comp"] == comp}
        for d, r in P.get(key, {}).get(comp, {}).items():
            if 6 < d <= 15: pts[d] = r["Q_planar"]; qd[d] = r["Q_dft"]
        ds = sorted(pts); a.plot([G0[comp] + d / 2 for d in ds], [pts[d] for d in ds], **ST[kind(k)])
    for d in (0, 2, 3, 4): qd[d] = DF25[f"{comp}/{d}"]["Q"]
    qd[6] = {"LaFeAsO": 0.279, "CaFeAsF": 0.207}[comp]
    for sel, st in ((lambda d: d in TR4, XTR), (lambda d: d not in TR4, XTE)):
        ds = [d for d in sorted(qd) if sel(d)]; a.plot([G0[comp] + d / 2 for d in ds], [qd[d] for d in ds], **st)
    a.axhline(0, color=GREY, lw=0.6); a.set_xlabel("gap g (Å)"); a.text(0.95, 0.05, title, transform=a.transAxes, ha="right", va="bottom", fontsize=7.5)
axd[0].set_ylabel("Q to midplane (e)")
for a, comp, title in ((axd[2], "LaFeAsO", "La–O | Fe–As"), (axd[3], "CaFeAsF", "Ca–F | Fe–As")):
    ds = [0, 2, 3, 4, 6]
    for n in [n for n in DP25[f"{comp}/2"] if n not in ("L", "q_half_dft", "p_dft", "dV_dft_V")]:
        kd = "lev" if n.startswith("W-pn") else "qat" if n.startswith("C-pn") else "efo"
        a.plot([G0[comp] + d / 2 for d in ds], [-DP25[f"{comp}/{d}"][n] * DP25[f"{comp}/{d}"]["p_dft"] for d in ds], **ST[kd])
    for sel, st in ((lambda d: d in TR4, XTR), (lambda d: d not in TR4, XTE)):
        dd = [d for d in ds if sel(d)]; a.plot([G0[comp] + d / 2 for d in dd], [-DP25[f"{comp}/{d}"]["p_dft"] for d in dd], **st)
    a.axhline(0, color=GREY, lw=0.6); a.set_xlabel("gap g (Å)"); a.text(0.95, 0.06, title, transform=a.transAxes, ha="right", va="bottom", fontsize=7.5)
axd[2].set_ylabel("dipole −p (e Å)")
for a_, l in zip(axd, "lmno"): a_.text(-0.42, 1.04, f"({l})", transform=a_.transAxes, fontsize=9)
for a_, l in zip(axt, "abc"): a_.text(-0.26, 1.04, f"({l})", transform=a_.transAxes, fontsize=9)
for a_, l in zip(axb, "defg"): a_.text(-0.42, 1.04, f"({l})", transform=a_.transAxes, fontsize=9)
fig.legend(*HL, fontsize=7.5, loc="upper center", ncol=5, handlelength=2.2, columnspacing=1.5, bbox_to_anchor=(0.53, 1.0))
save(fig, "fig2_v7_three_supervisions")

