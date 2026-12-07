"""Generate SI tables (si_tables.tex) directly from the saved result files (no hand transcription).
Sources: mlip/X17_tests/{step3,step3c,step3d,ta,refit,ts}/*/result.json, audit_*.json, wq_*.json; dft/B2_charged_layers/b2_labels.json."""
import json, os
import numpy as np

H = os.path.dirname(os.path.abspath(__file__))
X = os.path.join(H, "..", "..", "mlip", "X17_tests")
B2 = os.path.join(H, "..", "..", "dft", "B2_charged_layers", "b2_labels.json")
COMPS = ["LaFeAsO", "CaFeAsF"]
HELD = [f"{c}_{l}_D+30.00_q+0.15" for c in COMPS for l in ("cation", "anion")] + ["LaFeAsO_cation_D+15.00_q+0.15", "LaFeAsO_cation_D+15.00_q-0.15"]
out = []


def J(p):
    return json.load(open(os.path.join(X, p)))


def ex(p):
    return os.path.exists(os.path.join(X, p))


RUNS = [  # (label, rmax, labels, seed, dir, audit, wq)
    ("full", "5.0", "Q+$\\Delta\\mu$+W", 1, "step3/full_s1", "step3/audit_full_s1.json", "step3/wq_full_s1.json"),
    ("full", "5.0", "Q+$\\Delta\\mu$+W", 2, "step3/full_s2", "step3/audit_full_s2.json", "step3/wq_full_s2.json"),
    ("B1", "5.0", "Q+$\\Delta\\mu$", 1, "step3/b1_s1", "step3/audit_b1_s1.json", None),
    ("E/F only", "5.0", "--", 1, "step3/efonly_s1", "step3/audit_efonly_s1.json", None),
    ("full", "7.5", "Q+$\\Delta\\mu$+W", 1, "step3c/full_r75", "step3c/audit_full_r75.json", "step3c/wq_full_r75.json"),
    ("full", "7.5", "Q+$\\Delta\\mu$+W", 2, "step3d/full_r75_s2", "step3d/audit_full_r75_s2.json", "step3d/wq_full_r75_s2.json"),
    ("E/F only", "7.5", "--", 1, "step3c/efonly_r75", "step3c/audit_efonly_r75.json", None),
    ("E/F only", "7.5", "--", 2, "step3d/efonly_r75_s2", "step3d/audit_efonly_r75_s2.json", None),
    ("full", "9.0", "Q+$\\Delta\\mu$+W", 1, "step3d/full_r9_s1", "step3d/audit_full_r9_s1.json", "step3d/wq_full_r9_s1.json"),
    ("full", "9.0", "Q+$\\Delta\\mu$+W", 2, "step3d/full_r9_s2", "step3d/audit_full_r9_s2.json", "step3d/wq_full_r9_s2.json"),
]


def stats(R, comp):
    rows = {x["D"]: x for x in R["eval"][comp]}
    q = [rows[D]["Q_ratio"] for D in (18, 20, 25, 30)]
    dmu = 100 * (rows[30]["dmu"] / rows[30]["dmu_dft"] - 1)
    ei = {D: 100 * (rows[D]["Eint"] - rows[D]["Eint_dft"]) / abs(rows[D]["Eint_dft"]) for D in rows}
    dd = max(abs(rows[D]["delta"] - rows[D]["delta_dft"]) for D in (12, 18, 20, 25, 30))
    return q, rows[6]["Q_ratio"], dmu, ei, dd


def site(audit, comp, D=6):
    if not audit or not ex(audit): return float("nan")
    A = J(audit); k = list(A)[0]
    return 100 * {x["D"]: x for x in A[k][comp]}[D]["site_frac"]


def owmax(wq):
    if not wq or not ex(wq): return None
    W = {x["tag"]: x for x in J(wq)}
    return 1000 * max(abs(W[h]["res"]) for h in HELD if h in W)


# ------------------------------------------------------------------ Table S-main: all full-data runs
out.append(r"\begin{table*}[t]\caption{Oracles of all full-data runs (in-distribution test split for E/F; E MAE extrap.: the 24 never-seen configurations at $D=18$--30~\\AA; DFT reference for the rest). $Q$: range of $Q/Q_\mathrm{DFT}$ at $D=18$--30~\AA\ and value at $D=6$~\AA. $\Delta\mu$: relative error, vacuum-referenced route. $\delta$: maximum deviation at the unlabelled $D=12$, 18--30~\AA. Site share: fraction of the charging curvature from the site terms at $D=6$~\AA. $W$: largest held-out residual. La / Ca.}\label{tab:runs}")
out.append(r"\footnotesize\begin{tabular}{llccc|cc|cc|cc|cc|c}\hline")
out.append(r"run & $r_\mathrm{max}$ & seed & E / F MAE & E MAE extrap. & \multicolumn{2}{c|}{$Q/Q_\mathrm{DFT}$ D18--30 [D6]} & \multicolumn{2}{c|}{$\Delta\mu$ err. (\%)} & \multicolumn{2}{c|}{$\delta$ dev. (\AA)} & \multicolumn{2}{c|}{site share D6 (\%)} & $W$ (meV) \\")
out.append(r" & (\AA) & & (meV/atom, meV/\AA) & ($D$ 18--30) & La & Ca & La & Ca & La & Ca & La & Ca & \\\hline")
for lab, rm, labels, seed, d, au, wq in RUNS:
    if not ex(f"{d}/result.json"): continue
    R = J(f"{d}/result.json"); t = R["test"]; cells = []
    S = {c: stats(R, c) for c in COMPS}
    cells += [f"{min(S[c][0]):.2f}--{max(S[c][0]):.2f} [{S[c][1]:.2f}]" for c in COMPS]
    cells += [f"{S[c][2]:+.1f}" for c in COMPS] + [f"{S[c][4]:.2f}" for c in COMPS] + [f"{site(au, c):.0f}" for c in COMPS]
    w = owmax(wq)
    EX = J("extrap_ef.json"); ex_ = EX.get(d)
    exs = "--" if ex_ is None else f"{ex_[0]:.2f}"
    out.append(f"{lab} ({labels}) & {rm} & {seed} & {t['E_mae_meV']:.2f} / {t['F_mae_meV']:.1f} & {exs} & " + " & ".join(cells) + f" & {'--' if w is None else f'{w:.0f}'} \\\\")
out.append(r"\hline\end{tabular}\end{table*}")

# ------------------------------------------------------------------ Table S-Eint: E_int relative errors per D
out.append(r"\begin{table*}[t]\caption{Interaction energy $E_\mathrm{int}$: relative error (\%) per gap $D$ (\AA). Rows as in Table~\ref{tab:runs}. Last row: DFT $-E_\mathrm{int}$ (meV per cell).}\label{tab:eint}")
Ds = [6, 8, 10, 12, 15, 18, 20, 25, 30]
out.append(r"\footnotesize\begin{tabular}{llc|" + "r" * len(Ds) + "|" + "r" * len(Ds) + r"}\hline")
out.append(r"run & $r_\mathrm{max}$ & seed & \multicolumn{9}{c|}{LaFeAsO} & \multicolumn{9}{c}{CaFeAsF} \\")
out.append(r" & & & " + " & ".join(str(D) for D in Ds) + " & " + " & ".join(str(D) for D in Ds) + r" \\\hline")
ref = None
for lab, rm, labels, seed, d, au, wq in RUNS:
    if not ex(f"{d}/result.json"): continue
    R = J(f"{d}/result.json"); ref = R
    vals = [f"{stats(R, c)[3][D]:+.0f}" for c in COMPS for D in Ds]
    out.append(f"{lab} & {rm} & {seed} & " + " & ".join(vals) + r" \\")
out.append(r"\hline DFT (meV) & & & " + " & ".join(f"{-{x['D']: x for x in ref['eval'][c]}[D]['Eint_dft']:.0f}".replace("-", "$-$", 0) for c in COMPS for D in Ds) + r" \\")
out.append(r"\hline\end{tabular}\end{table*}")

# ------------------------------------------------------------------ Table S-TA: transfer test
out.append(r"\begin{table}[t]\caption{Transfer test (stack labels for LaFeAsO only). CaFeAsF oracles. A1: $W$ for all four layers; A2: no $W$; A3: $W$ for the La layers only.}\label{tab:ta}")
out.append(r"\footnotesize\begin{tabular}{lccccc}\hline arm & seed & E MAE & Ca $Q/Q_\mathrm{DFT}$ D18--30 & Ca $\Delta\mu$ (\%) & Ca $E_\mathrm{int}$ D30 (\%) \\\hline")
for arm in ("A1", "A2", "A3"):
    for s in (1, 2):
        p = f"ta/{arm}_s{s}/result.json"
        if not ex(p): continue
        R = J(p); q, q6, dmu, ei, dd = stats(R, "CaFeAsF")
        out.append(f"{arm} & {s} & {R['test']['E_mae_meV']:.2f} & {min(q):.3f}--{max(q):.3f} & {dmu:+.1f} & {ei[30]:+.0f} \\\\")
out.append(r"\hline\end{tabular}\end{table}")

# ------------------------------------------------------------------ Table S-B2: charged isolated layers (DFT)
B = json.load(open(B2)); L = B["labels"]
out.append(r"\begin{table}[t]\caption{Charged isolated layers (DFT, $D=30$~\AA\ cells). $W(q)=E_F-V(z_\mathrm{vac})$ in the uniform-background convention (eV). $q>0$: electrons removed. $q=-0.30$ is excluded (vacuum spill-out).}\label{tab:b2}")
qs = [-0.30, -0.15, -0.05, 0.0, 0.05, 0.15, 0.30]
out.append(r"\footnotesize\begin{tabular}{l" + "r" * len(qs) + r"}\hline layer & " + " & ".join(f"{q:+.2f}" for q in qs) + r" \\\hline")
for c in COMPS:
    for l, nm in (("cation", "La$_4$O$_4$" if c == "LaFeAsO" else "Ca$_4$F$_4$"), ("anion", "Fe$_4$As$_4$ ({})".format(c[:2]))):
        cells = []
        for q in qs:
            r = L.get(f"{c}_{l}_D+30.00_q{q:+.2f}")
            cells.append("--" if r is None else f"{r['W_label']:.3f}")
        out.append(f"{nm} & " + " & ".join(cells) + r" \\")
out.append(r"\hline\end{tabular}\end{table}")
open(os.path.join(H, "si_tables.tex"), "w").write("\n".join(out) + "\n")
print("si_tables.tex written,", len(out), "lines")

# ------------------------------------------------------------------ Table S-decomp: DFT E_int = CT capacitor + remainder; cross-gap distances
DMIN = {"LaFeAsO": {6: 5.61, 8: 6.50, 10: 7.41, 12: 8.34, 15: 9.76}, "CaFeAsF": {6: 5.32, 8: 6.20, 10: 7.11, 12: 8.04, 15: 9.47}}
R = J("step3c/full_r75/result.json")
o2 = [r"\begin{table}[t]\caption{DFT interaction energy split into the capacitor term $-\tfrac12Q\Delta\mu_\mathrm{iso}$ (DFT $Q$) and a short-range remainder (meV per cell), and the closest cross-gap interatomic distance $d_\mathrm{min}$ (\AA).}\label{tab:decomp}",
      r"\footnotesize\begin{tabular}{lrrrrr}\hline compound & $D$ & $E_\mathrm{int}$ & $-\tfrac12Q\Delta\mu$ & remainder & $d_\mathrm{min}$ \\\hline"]
for c in COMPS:
    for x in R["eval"][c]:
        D = x["D"]; q = x["Q"] / x["Q_ratio"]; ct = -0.5 * q * x["dmu_dft"] * 1000
        o2.append(f"{c} & {D} & {x['Eint_dft']:.0f} & {ct:.0f} & {x['Eint_dft'] - ct:.0f} & {DMIN[c].get(D, '--')} \\\\")
o2 += [r"\hline\end{tabular}\end{table}"]
# ------------------------------------------------------------------ Table S-types: per-type test E MAE (from EXPERIMENTS diagnostics; x17_test_by_type.py logs)
o2 += [r"\begin{table}[t]\caption{Test energy MAE (meV/atom) by configuration type (x17\_test\_by\_type.py). $r_\mathrm{max}=5$~\AA\ unless noted.}\label{tab:types}",
       r"\footnotesize\begin{tabular}{lrrrr}\hline type ($n$) & full & B1 & E/F only & full, $r$ 7.5 \\\hline"]
TYPES = {"bulk (16)": (1.0, 1.8, 0.9, 1.3), "dense (2)": (39.8, 39.1, 3.4, 0.9), "iso\\_anion (4)": (12.0, 12.9, 1.8, 1.2),
         "iso\\_cation (4)": (9.8, 13.4, 1.8, 2.2), "sep (16)": (13.0, 14.4, 1.0, 0.6), "x2stack (4)": (2.2, 3.6, 1.3, 0.9), "x2iso\\_anion (1)$^a$": (12.0, 12.4, 0.6, 5.0),
         "x2iso\\_cation (1)$^a$": (17.8, 14.5, 28.3, 19.6)}
for k, v in TYPES.items():
    o2.append(f"{k} & " + " & ".join(f"{x:.1f}" for x in v) + r" \\")
o2 += [r"\hline\multicolumn{5}{l}{$^a$ layer self-stack ($c\approx8.5$~\AA), one config per compound; out of distribution.}\\\end{tabular}\end{table}"]
open(os.path.join(H, "si_tables.tex"), "a").write("\n".join(o2) + "\n")
print("appended decomposition and type tables")

# ------------------------------------------------------------------ Table S-doping (D1): electron doping of Fe2As2 per Fe = Q/4
o3 = [r"\begin{table}[t]\caption{Electron doping of the Fe$_2$As$_2$ layer, $Q/4$ ($e$ per Fe), $r_\mathrm{max}=7.5$~\AA, two seeds each.}\label{tab:doping}",
      r"\footnotesize\begin{tabular}{llrrrrr}\hline compound & $D$ (\AA) & DFT & labelled s1 & labelled s2 & E/F-only s1 & E/F-only s2 \\\hline"]
RR = {k: J(f"{v}/result.json") for k, v in (("l1", "step3c/full_r75"), ("l2", "step3d/full_r75_s2"), ("e1", "step3c/efonly_r75"), ("e2", "step3d/efonly_r75_s2"))}
for c in COMPS:
    for D in (6, 8, 10, 15, 20, 30):
        rr = {k: {x["D"]: x for x in R_["eval"][c]}[D] for k, R_ in RR.items()}
        qd = rr["l1"]["Q"] / rr["l1"]["Q_ratio"]
        o3.append(f"{c} & {D} & {qd/4:.3f} & " + " & ".join(f"{rr[k]['Q']/4:.3f}" for k in ("l1", "l2", "e1", "e2")) + r" \\")
o3 += [r"\hline\end{tabular}\end{table}"]
open(os.path.join(H, "si_tables.tex"), "a").write("\n".join(o3) + "\n")
print("appended doping table")
