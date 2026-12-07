"""SI tables for the twelve-layer transfer test (X24). Reads saved results only; writes si_x24_tables_v2.tex (v1: first draft; never overwritten).
Sources: dft/X24_extension/analysis/x24_eval_scores.json, x24_eval_dft.json (analyze_x24_eval.py);
mlip/x24_code/frozen_predictions/*.x24_eval.json (checksummed predictions); mlip/x24_code/hx1/*.json (hx1_eval.py)."""
import json, os, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(H, "..", "..")
A = os.path.join(R, "dft", "X24_extension", "analysis"); M = os.path.join(R, "mlip", "x24_code")
S = json.load(open(os.path.join(A, "x24_eval_scores.json"))); DFT = json.load(open(os.path.join(A, "x24_eval_dft.json")))
W = ["W_s2026101902", "W_s2026102401"]; E = sorted(n for n in S if n.startswith("EF_"))
FP = {n: json.load(open(os.path.join(M, "frozen_predictions", f"{n}.x24_eval.json"))) for n in W}
SH = {"Bi2O2": "BiO", "Pb2F2": "PbF", "Y2O2": "YO", "La2O2": "LaO", "Ca2F2": "CaF", "Fe2As2": "FeAs", "Cr2Si2": "CrSi", "Co2As2": "CoAs",
      "Ni2As2": "NiAs", "Fe2Bi2": "FeBi", "Cr2As2": "CrAs", "Pd2As2": "PdAs"}
lab = lambda c: "[{}]$|$[{}]".format(*(SH[x] for x in c.split("_")))
out = []
# ---- Table A: per pairing
P0 = S[W[0]]["pairings"]; comps = sorted(P0, key=lambda c: P0[c]["dmu_dft"])
out += [r"\begin{table*}[t]", r"\caption{Twelve-layer model, unseen pairings. $\Delta\mu$ of the isolated layers (eV; DFT, and $\mu$-MLIP seeds separated by a slash), DFT charge $Q$ ($e$ per cell) at $D=10$ and 15~\AA, $Q/Q_\mathrm{DFT}$ of the two $\mu$-MLIP seeds at $D=6$, 10, 15~\AA, and the range of $Q/Q_\mathrm{DFT}$ at $D=10$, 15~\AA\ over six E/F-only models. Last rows: the validation pairing and the pairing with $|\Delta\mu_\mathrm{DFT}|<0.5$~eV, not scored.}\label{tab:x24}",
        r"\begin{ruledtabular}", r"\begin{tabular}{lccccccc}",
        r"pairing & $\Delta\mu_\mathrm{DFT}$ & $\Delta\mu$, $\mu$-MLIP & $Q_\mathrm{DFT}$, $D=10$ & $Q_\mathrm{DFT}$, 15 & $\mu$-MLIP, $D=6$ & $\mu$-MLIP, $D=10$ / 15 & E/F only, $D=10$, 15 \\", r"\hline"]
def row(c, which="test"):
    if which == "test":
        rr = {n: {r["D"]: r for r in S[n]["pairings"][c]["rows"]} for n in W + E}
        dmu_dft = S[W[0]]["pairings"][c]["dmu_dft"]
        dmu = "/".join(f"{np.mean([r['dmu'] for r in rr[n].values()]):.2f}" for n in W)
        q = {D: rr[W[0]][D]["Q_dft"] for D in (10, 15)}
        r6 = "/".join(f"{rr[n][6]['ratio']:.2f}" for n in W)
        r1015 = " / ".join("/".join(f"{rr[n][D]['ratio']:.2f}" for n in W) for D in (10, 15))
        ef = [rr[n][D]["ratio"] for n in E for D in (10, 15)]
    else:   # validation pairing: DFT from x24_eval_dft.json, prediction from the frozen files
        d = {r["D"]: r for r in DFT[c]["rows"]}; dmu_dft = float(np.mean([r["dmu"] for r in d.values()]))
        pr = {n: {r["D"]: r for r in FP[n]["valid_pairings"][c]} for n in W}
        dmu = "/".join(f"{np.mean([r['dmu'] for r in pr[n].values()]):.2f}" for n in W)
        q = {D: d[D]["Q"] for D in (10, 15)}
        r6 = "/".join(f"{pr[n][6]['Q'] / d[6]['Q']:.2f}" for n in W)
        r1015 = " / ".join("/".join(f"{pr[n][D]['Q'] / d[D]['Q']:.2f}" for n in W) for D in (10, 15))
        ef = None
    efs = f"${min(ef):+.2f}$ to ${max(ef):+.2f}$" if ef else "--"
    lb = lab(c) + (r"\footnotemark[1]" if which == "valid" else "")
    return f"{lb} & ${dmu_dft:+.2f}$ & ${dmu}$ & ${q[10]:+.4f}$ & ${q[15]:+.4f}$ & ${r6}$ & {r1015} & {efs} \\\\"
for c in comps:
    if P0[c]["eligible"]: out.append(row(c))
out += [r"\hline", row("Pb2F2_Co2As2", "valid"), row("Y2O2_Fe2Bi2")]
out += [r"\end{tabular}", r"\end{ruledtabular}", r"\footnotetext[1]{Validation pairing (not used by the scheduler or the EMA).}", r"\end{table*}", ""]
# ---- Table B: per compound test errors
HX = {n: json.load(open(os.path.join(M, "hx1", f"{n}.json")))["per_comp"] for n in W}
PUB = {s: json.load(open(os.path.join(M, "hx1", f"pub_W-pn_s{s}.json")))["per_comp"] for s in ("2026101902", "2026102401")}
EFH = {n: json.load(open(os.path.join(M, "hx1", f"{n}.json")))["per_comp"] for n in E}
cs = [c for c in HX[W[0]] if c != "ALL"]
out += [r"\begin{table}[b]", r"\caption{Test errors per compound (MAE; energy meV/atom, force meV/\AA): the two $\mu$-MLIP seeds of the twelve-layer model, the two-compound $\mu$-MLIP of the main text (ref., same seeds), and the range over six E/F-only models. The CaFeAsF value of every model contains one probe configuration of the old data with an error of $\approx24$~meV/atom.}\label{tab:x24fit}",
        r"\begin{ruledtabular}", r"\begin{tabular}{lcccc}", r"compound & $E$, $\mu$-MLIP & $F$, $\mu$-MLIP & $E$, ref. & $E$, E/F only \\", r"\hline"]
for c in cs:
    e = "/".join(f"{HX[n][c]['E_mae']:.2f}" for n in W); f = "/".join(f"{HX[n][c]['F_mae']:.1f}" for n in W)
    pub = "/".join(f"{PUB[s][c]['E_mae']:.2f}" for s in PUB) if c in PUB["2026101902"] else "--"
    ev = [EFH[n][c]["E_mae"] for n in E]
    name = c if "_" not in c else lab(c)
    out.append(f"{name} & {e} & {f} & {pub} & {min(ev):.2f}--{max(ev):.2f} \\\\")
out += [r"\end{tabular}", r"\end{ruledtabular}", r"\end{table}", ""]
# ---- Table C: held-out level q = +0.15
out += [r"\begin{table}[b]", r"\caption{Held-out chemical-potential level, $q=+0.15\,e$: model minus DFT (meV), two seeds, for the layers of the twelve-layer model.}\label{tab:x24lev}",
        r"\begin{ruledtabular}", r"\begin{tabular}{llc}", r"compound & layer & residual \\", r"\hline"]
L = {n: FP[n]["levels"] for n in W}
for k in sorted(k for k in L[W[0]] if "q+0.15" in k):
    v = L[W[0]][k]; comp, layer = v["comp"], v["layer"]
    nm = comp.split("_")[0 if layer == "cation" else 1] if "_" in comp else {"LaFeAsO": {"cation": "La2O2", "anion": "Fe2As2"}, "CaFeAsF": {"cation": "Ca2F2", "anion": "Fe2As2"}}[comp][layer]
    res = "/".join(f"{L[n][k]['res'] * 1000:+.0f}" for n in W)
    out.append(f"{comp if '_' not in comp else lab(comp)} & [{SH[nm]}] & ${res}$ \\\\")
out += [r"\end{tabular}", r"\end{ruledtabular}", r"\end{table}"]
fn = os.path.join(H, "si_x24_tables_v2.tex"); assert not os.path.exists(fn)
out = [("{}" + l if l.startswith("[") else l) for l in out]     # a row starting with "[" after "\\\\" would be read as \\\\[<length>]
open(fn, "w").write("% generated by make_si_x24.py; do not edit by hand\n" + "\n".join(out) + "\n"); print("written", fn)
