"""PRL Fig. 3, v8 (2026-11-16; = v7 with panel (f) restricted to the 13 scored pairings, Y2O2|Fe2Bi2 no longer drawn; v7 docstring follows)
v7 (2026-11-14; = v6 with the panel-(e) title saying 13 scored pairings): top row = fig3_v5_unseen (a-d, X21, same code and data);
bottom row = X24 transfer test (twelve layers, fourteen unseen pairings; predictions frozen before the DFT):
  (e) Q/Q_DFT at D = 10 and 15 A for the 13 scored pairings (|dmu_DFT| >= 0.5 eV), sorted by dmu_DFT;
      mu-MLIP 2 seeds, E/F-only 6 seeds trained on the same data. Y2O2|Fe2Bi2 (dmu_DFT = -0.10 eV, not scored) left out (SI).
  (f) predicted dmu against DFT dmu (isolated layers, mean over D = 6/10/15), all 14 test pairings + the validation pairing.
Data: dft/X24_extension/analysis/x24_eval_scores.json and x24_eval_dft.json (analyze_x24_eval.py). Writes fig3_v6_unseen.* only."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["pdf.fonttype"] = 42; plt.rcParams["svg.fonttype"] = "none"
plt.rcParams.update({"font.size": 8.5, "font.family": "Arial", "font.weight": "bold", "axes.labelweight": "bold", "axes.titleweight": "bold",
                     "axes.linewidth": 1.3, "xtick.major.width": 1.3, "ytick.major.width": 1.3, "xtick.major.size": 3.5, "ytick.major.size": 3.5,
                     "axes.spines.top": True, "axes.spines.right": True, "axes.edgecolor": "black", "legend.frameon": False,
                     "mathtext.fontset": "custom", "mathtext.rm": "Arial:bold", "mathtext.it": "Arial:bold:italic", "mathtext.bf": "Arial:bold"})
LEV, EFO, DFT, GREY = "#E0301E", "#7A8494", "#1B2A41", "#8A94A6"
H = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(H, "..", "..", "..")
X = os.path.join(R, "mlip", "X17_tests"); A24 = os.path.join(R, "dft", "X24_extension", "analysis")
SEEDS = ["2026101902", "2026102401"]
NAME = {"efo": "E/F only", "lev": "μ-MLIP"}
ST = {"efo": dict(color=EFO, marker="D", ms=3.4, lw=0.8, ls="--", mfc="none", mew=0.9, zorder=2),
      "lev": dict(color=LEV, marker="o", ms=4.8, lw=1.1, ls="--", mfc="none", mew=1.1, zorder=4)}
load = lambda p: json.load(open(p))

fig = plt.figure(figsize=(7.0, 5.0))
gt = fig.add_gridspec(1, 4, left=0.085, right=0.985, top=0.86, bottom=0.6, wspace=0.55)
gb = fig.add_gridspec(1, 2, left=0.085, right=0.985, top=0.43, bottom=0.13, wspace=0.28, width_ratios=[2.25, 1])
ax = [fig.add_subplot(gt[0, i]) for i in range(4)]; ae, af = fig.add_subplot(gb[0, 0]), fig.add_subplot(gb[0, 1])

# ---- (a-d): identical to fig3_v5_unseen (make_prl_figs_v5.py)
PR = load(os.path.join(X, "x21", "predict.json"))
DF = load(os.path.join(R, "dft", "X21_unseen_pairs", "results", "x21_dft.json"))
G = ["g06.84", "g09.34", "g14.34"]; GV = [6.84, 9.34, 14.34]
MOD = {"lev": [f"x20/W-pn_s{s}/final_ema_state.pt" for s in SEEDS], "efo": [k for k in PR if "efonly" in k]}
PAN = [("LaO_FeAsCa", 0, "La–O | Fe–As of CaFeAsF\n(seen layers, new pairing)"), ("LaO_CaF", 0, "La–O | Ca–F\n(unseen pair)"),
       ("LaO_FeAs_CaF", 1, "trilayer: Fe–As layer"), ("LaO_FeAs_CaF", 2, "trilayer: Ca–F layer")]
for a, (case, il, title) in zip(ax, PAN):
    a.axhline(0, color=GREY, lw=0.6); a.axhline(1, color=DFT, lw=0.8); a.axhspan(0.8, 1.2, color=GREY, alpha=0.18, lw=0)
    for k in ("efo", "lev"):
        for s, m in enumerate(MOD[k]):
            v = [PR[m][f"{case}/{g}"]["Q_planar"][il] / DF[f"{case}/{g}"]["Q"][il] for g in G]
            a.plot(GV, v, label=NAME[k] if s == 0 else None, **ST[k])
    a.set_title(title, fontsize=6.5); a.set_xlabel("gap g (Å)"); a.set_ylim(-3.0, 3.0); a.set_xticks([7, 10, 14])
ax[0].set_ylabel("Q$_{layer}$ / Q$_{DFT}$")

# ---- (e,f): X24
S = load(os.path.join(A24, "x24_eval_scores.json")); DD = load(os.path.join(A24, "x24_eval_dft.json"))
W = [f"W_s{s}" for s in SEEDS]; E = sorted(n for n in S if n.startswith("EF_"))
assert len(E) == 6 and all(n in S for n in W)
P0 = S[W[0]]["pairings"]
comps = sorted([c for c, p in P0.items() if p["eligible"]], key=lambda c: P0[c]["dmu_dft"])
assert len(comps) == 13 and "Y2O2_Fe2Bi2" not in comps
SH = {"Bi2O2": "Bi–O", "Pb2F2": "Pb–F", "Y2O2": "Y–O", "La2O2": "La–O", "Fe2As2": "Fe–As", "Cr2Si2": "Cr–Si", "Co2As2": "Co–As", "Ni2As2": "Ni–As",
      "Fe2Bi2": "Fe–Bi", "Cr2As2": "Cr–As", "Pd2As2": "Pd–As"}
short = lambda c: "{} | {}".format(*(SH[x] for x in c.split("_")))
a = ae; a.axhline(0, color=GREY, lw=0.6); a.axhline(1, color=DFT, lw=0.8); a.axhspan(0.8, 1.2, color=GREY, alpha=0.18, lw=0)
for k, models, dx in (("efo", E, -0.17), ("lev", W, 0.17)):
    for j, n in enumerate(models):
        for i, c in enumerate(comps):
            v = [r["ratio"] for r in S[n]["pairings"][c]["rows"] if r["D"] >= 10]
            x = i + dx + (j - (len(models) - 1) / 2) * (0.035 if k == "efo" else 0.06)
            a.plot([x, x], [min(v), max(v)], color=ST[k]["color"], lw=0.8, zorder=ST[k]["zorder"])
            a.plot([x] * len(v), v, ls="none", marker=ST[k]["marker"], ms=ST[k]["ms"] * 0.8, mfc="none", mew=ST[k]["mew"],
                   color=ST[k]["color"], zorder=ST[k]["zorder"], label=NAME[k] if (i == 0 and j == 0) else None)
a.set_xticks(range(len(comps))); a.set_xticklabels([short(c) for c in comps], rotation=55, ha="right", fontsize=6.3)
a.set_xlim(-0.6, len(comps) - 0.4); a.set_ylim(-2.2, 2.6); a.set_ylabel("Q / Q$_{DFT}$, D = 10, 15 Å")
for i, c in enumerate(comps): a.text(i, 2.5, f"{P0[c]['dmu_dft']:.2f}", ha="center", va="top", fontsize=5.6, color=DFT)
a.text(-0.6, 2.62, "Δμ$_{DFT}$ (eV):", fontsize=5.6, color=DFT, va="bottom")
# (f) dmu parity, the 13 scored pairings (same as e)
a = af; lo, hi = -2.8, 2.6
a.plot([lo, hi], [lo, hi], color=DFT, lw=0.8); a.axhline(0, color=GREY, lw=0.6); a.axvline(0, color=GREY, lw=0.6)
allc = comps; assert len(allc) == 13
for k, models in (("efo", E), ("lev", W)):
    for n in models:
        P = S[n]["pairings"]
        x = [P[c]["dmu_dft"] for c in allc]; y = [np.mean([r["dmu"] for r in P[c]["rows"]]) for c in allc]
        a.plot(x, y, ls="none", marker=ST[k]["marker"], ms=ST[k]["ms"] * 0.85, mfc="none", mew=ST[k]["mew"], color=ST[k]["color"], zorder=ST[k]["zorder"])
a.set_xlim(-0.2, 2.4); a.set_ylim(lo, hi); a.set_xlabel("Δμ$_{DFT}$ (eV)"); a.set_ylabel("Δμ$_{model}$ (eV)")
for a_, l in zip(ax, "abcd"): a_.text(-0.5, 1.08, f"({l})", transform=a_.transAxes, fontsize=9)
ae.text(-0.085, 1.03, "(e)", transform=ae.transAxes, fontsize=9); af.text(-0.3, 1.03, "(f)", transform=af.transAxes, fontsize=9)
ae.text(0.5, 1.09, "12 layers, 13 unseen pairings (predicted before DFT)", transform=ae.transAxes, ha="center", fontsize=7)
fig.legend(*ax[0].get_legend_handles_labels(), fontsize=7.5, loc="upper center", ncol=2, handlelength=1.6, bbox_to_anchor=(0.53, 1.0))
out = os.path.join(H, "fig3_v8_unseen"); assert not os.path.exists(out + ".pdf"), "versioned file exists"
fig.savefig(out + ".pdf"); fig.savefig(out + ".png", dpi=300); print("written", out)
