"""Fig. 1, v10 (2026-11-12, DRAFT for the layer extension): panel (a) with different anion layers in the two trained pairs and an
unseen cation|anion pairing: trained [LaO]|[FeAs], trained [BiO]|[CrAs], unseen [BiO]|[FeAs] (BiOFeAs; geometry from P1 tight_relax).
The Bi/Cr data do not exist yet in the paper: this panel anticipates X24. Writes fig1_v10_concept.*.
Fig. 1, v9 (2026-11-12): panel (a) shows the two trained layer pairs and one unseen combination ([LaO] on [CaF]),
drawn from our relaxed cells (dft/X2_physics_probe, D = 0): layer heights and in-plane constants as computed. Writes fig1_v9_concept.*.
Fig. 1, v8 (2026-11-12): mirror-solution panel removed (user: not necessary; the reversal is shown by data in Fig. 2).
Top row: (a) structure, (b) closed system, (c) levels; architecture is (d). Writes fig1_v8_concept.*.
Fig. 1, v7 (2026-11-12): new first panel (a), the crystal-structure prototype of the 1111 family (LaFeAsO, ZrCuSiAs type,
experimental a = 4.03 A, c = 8.74 A, z_La = 0.14154, z_As = 0.65120; Kamihara 2008), drawn in oblique projection; former (a)-(d)
become (b)-(e). Writes fig1_v7_concept.*.
Fig. 1, v6 (2026-11-11): panel (d) redrawn as a schematic (per-atom rows, coloured columns, block arrows, one loss
equation), in the manner the user asked for; little text. Panels (a)-(c) as v5. Writes fig1_v6_concept.*.
Fig. 1, v5 (2026-11-11): panel (d) simplified after the user's own edit (no grey sub-text in the solve box, losses as
plain labels) and the loss functions written into the three supervision boxes. Writes fig1_v6_concept.*; v4 files untouched.
Fig. 1, v4 (2026-11-11): bottom row shows the three supervisions (levels-only headline). Copy of make_fig1_v3.py.
Fig. 1, v3 (2026-11-10): adds panel (c), the mirror solution; the architecture becomes (d). Writes fig1_v6_concept.*
only; make_fig1.py and fig1_concept.* are unchanged.
Fig. 1: (a) closed two-conductor system; (b) levels before/after contact; (c) training architecture of the variational
multipole model (TCCP-style flow: structure -> backbone -> heads -> constrained variational solve -> E, F, mu -> losses)."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["pdf.fonttype"] = 42      # TrueType text: stays editable in Illustrator / Inkscape
plt.rcParams["svg.fonttype"] = "none"
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch

H = os.path.dirname(os.path.abspath(__file__))
plt.rcParams.update({"font.size": 7.5, "font.family": "Arial", "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold"})
INK, MUTED, BLUE, ORANGE, GREEN, RED, GREY = "#1B2A41", "#5A6478", "#2F6DB5", "#C2620F", "#2E8B57", "#B23A3A", "#E6E9EF"
LBLUE, LGREEN, LORANGE, LGREY, LRED = "#E8EFF8", "#EAF5EE", "#FBEFE3", "#EEF1F5", "#F8E1E1"
fig = plt.figure(figsize=(7.0, 4.6))
axS = fig.add_axes([0.0, 0.585, 0.36, 0.415])
axA = fig.add_axes([0.37, 0.58, 0.36, 0.42]); axB = fig.add_axes([0.735, 0.58, 0.265, 0.42])
axC = fig.add_axes([0.0, 0.0, 1.0, 0.60])
for a in (axA, axB, axC):
    a.set_xlim(0, 1); a.set_ylim(0, 1); a.axis("off")
axB.set_xlim(0, 0.66)


def arrow(a, p, q, color=INK, style="-|>", lw=1.0, ms=9, ls="-", rad=0.0):
    a.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=ms, color=color, lw=lw, linestyle=ls,
                                connectionstyle=f"arc3,rad={rad}"))


def box(a, x, y, w, h, txt, fc, ec, fs=6.8, weight="normal", color=INK, ha="center"):
    a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.006,rounding_size=0.012", fc=fc, ec=ec, lw=0.8))
    tx = x + w / 2 if ha == "center" else x + 0.008
    a.text(tx, y + h / 2, txt, ha=ha, va="center", fontsize=fs, weight=weight, color=color, linespacing=1.35)


# ------------------------------------------------------------------ (a) trained pairs and an unseen combination
import numpy as np
from matplotlib.patches import Circle
a = axS; a.axis("off"); a.set_aspect("equal")
SP = {"La": ("#5DBB63", 0.50), "O": ("#E0301E", 0.27), "Bi": ("#E377C2", 0.50), "Cr": ("#2CA6A4", 0.42), "Fe": ("#C2620F", 0.40), "As": ("#7E57C2", 0.40)}
# layer = (metal, ligand, in-plane a, height of the outer atoms above/below the central plane); values from the relaxed cells
LAY = {"LaO": ("O", "La", 4.047, 1.239, "#F3D9C0", "[LaO]$^{+}$"), "BiO": ("O", "Bi", 3.924, 1.287, "#F3D9C0", "[BiO]$^{+}$"), "CrAs": ("Cr", "As", 3.924, 1.548, "#C9D3E3", "[CrAs]$^{-}$"),
       "FeAs": ("Fe", "As", 4.047, 1.272, "#C9D3E3", "[FeAs]$^{-}$")}
def pr(x, y, z): return y + 0.30 * x, z + 0.16 * x
def layer(key, x0, zc):
    cen, out, A0, h, band, lab = LAY[key]; ats = []
    for ix in range(0, 3):
        for iy in range(0, 2):
            for sp, fx, fy, dz in ((cen, 0.75, 0.25, 0), (cen, 0.25, 0.75, 0), (out, 0.25, 0.25, h), (out, 0.75, 0.75, -h)):
                x, y = (fx + ix) * A0, (fy + iy) * A0
                if x <= 2 * A0 + 0.01 and y <= 1 * A0 + 0.01: ats.append((sp, x, y, zc + dz))
    W = 1 * A0 + 0.60 * A0
    a.add_patch(Rectangle((x0 - 0.75, zc - h - 0.55 + 0.65), W + 1.5, 2 * h + 1.1, fc=band, ec="none", alpha=0.55, zorder=0))
    P3 = np.array([[x, y, z] for _, x, y, z in ats])
    for m in range(len(ats)):
        for n in range(m + 1, len(ats)):
            if ats[m][0] != ats[n][0] and np.linalg.norm(P3[m] - P3[n]) < 2.75:
                (u0, v0), (u1, v1) = pr(*P3[m]), pr(*P3[n])
                a.plot([x0 + u0, x0 + u1], [v0, v1], color="#6B7385", lw=0.8, zorder=1 + 0.01 * (20 - (P3[m][0] + P3[n][0]) / 2), solid_capstyle="round")
    for sp, x, y, z in ats:
        u, v = pr(x, y, z); a.add_patch(Circle((x0 + u, v), SP[sp][1] * 0.9, fc=SP[sp][0], ec=INK, lw=0.45, zorder=1 + 0.01 * (20 - x) + 0.005))
    return W, lab
COLS = [("LaO", "FeAs", "trained"), ("BiO", "CrAs", "trained"), ("BiO", "FeAs", "unseen")]
x0 = 0.0; ZT, ZB = 4.6, 0.0
for top, bot, tag in COLS:
    W, lt = layer(top, x0, ZT); _, lb = layer(bot, x0, ZB)
    a.text(x0 + W / 2, ZT + 3.15, lt, fontsize=6.3, ha="center", va="center", weight="bold"); a.text(x0 + W / 2, ZB - 1.75, lb, fontsize=6.3, ha="center", va="center", weight="bold")
    a.text(x0 + W / 2, ZT + 4.95, tag, fontsize=6.8, ha="center", va="center", weight="bold", color=GREEN if tag == "unseen" else INK)
    if tag == "unseen": a.add_patch(Rectangle((x0 - 1.1, ZB - 2.5), W + 2.2, ZT - ZB + 8.3, fc="none", ec=GREEN, lw=1.0, ls="--", zorder=5))
    x0 += W + 2.9
lx = -0.4
for k, sp in enumerate(("La", "Bi", "O", "Fe", "Cr", "As")):
    a.add_patch(Circle((lx + 4.05 * k, -4.3), SP[sp][1] * 0.8, fc=SP[sp][0], ec=INK, lw=0.45)); a.text(lx + 4.05 * k + 0.6, -4.3, sp, fontsize=6.3, va="center")
a.set_xlim(-2.0, x0 - 1.2); a.set_ylim(-5.4, ZT + 7.2)
a.text(0.0, 0.985, "(a)", fontsize=9, weight="bold", va="top", transform=a.transAxes)

# ------------------------------------------------------------------ (b) system
a = axA
a.text(0.01, 0.97, "(b)", fontsize=9, weight="bold", va="top")
a.add_patch(Rectangle((0.14, 0.20), 0.12, 0.60, fc="#F3D9C0", ec=INK, lw=0.8))
a.add_patch(Rectangle((0.62, 0.20), 0.12, 0.60, fc="#C9D3E3", ec=INK, lw=0.8))
a.text(0.20, 0.85, "[LaO] / [CaF]\n(cation layer)", ha="center", fontsize=6.8)
a.text(0.68, 0.85, "[FeAs]\n(anion layer)", ha="center", fontsize=6.8)
a.text(0.20, 0.49, "+Q", ha="center", fontsize=11, color=RED, weight="bold"); a.text(0.68, 0.49, "−Q", ha="center", fontsize=11, color=BLUE, weight="bold")
arrow(a, (0.61, 0.68), (0.27, 0.68), color=GREEN); a.text(0.44, 0.71, "e$^-$ transfer", ha="center", fontsize=6.5, color=GREEN)
for y in (0.42, 0.48, 0.54):
    arrow(a, (0.29, y), (0.59, y), color="#9AA5B8", lw=0.6, ms=6)
a.text(0.44, 0.58, "field", ha="center", fontsize=6, color=MUTED)
arrow(a, (0.27, 0.30), (0.61, 0.30), color=MUTED, style="<|-|>"); a.text(0.44, 0.24, "vacuum gap D", ha="center", fontsize=6.3, color=MUTED)
a.text(0.86, 0.55, "closed:\nq$_{tot}$ = 0\nno reservoir\n\nQ = C Δμ\nμ$_{cat}$ = μ$_{an}$", ha="center", va="center", fontsize=6.3, color=INK)

# ------------------------------------------------------------------ (b) levels
a = axB
a.text(0.01, 0.97, "(c)", fontsize=9, weight="bold", va="top")
a.plot([0.05, 0.62], [0.86, 0.86], color=MUTED, lw=0.8, ls="--"); a.text(0.33, 0.88, "vacuum level", ha="center", fontsize=6, color=MUTED)
a.plot([0.07, 0.27], [0.62, 0.62], color=ORANGE, lw=2); a.text(0.17, 0.555, "E$_F^{cat}$", ha="center", fontsize=7, color=ORANGE)
a.plot([0.40, 0.60], [0.40, 0.40], color=BLUE, lw=2); a.text(0.50, 0.335, "E$_F^{an}$", ha="center", fontsize=7, color=BLUE)
arrow(a, (0.335, 0.62), (0.335, 0.40), color=INK, style="<|-|>"); a.text(0.35, 0.51, "Δμ$_{iso}$", fontsize=7)
arrow(a, (0.17, 0.85), (0.17, 0.63), color=MUTED, style="<|-|>", lw=0.6, ms=6); a.text(0.02, 0.74, "μ$_{cat}$", fontsize=6.5, color=MUTED)
a.text(0.33, 0.16, "contact: charge flows until\nQ(g − δ) / 2ε$_0$A = Δμ$_{iso}$", ha="center", fontsize=6.5)

# ------------------------------------------------------------------ (d) architecture as a schematic
from matplotlib.patches import FancyArrow, Circle
a = axC
a.text(0.005, 0.985, "(d)", fontsize=9, weight="bold", va="top")
ROW = {"1": 0.83, "i": 0.63, "N": 0.33}
CB, CO, CG = "#DCE6F4", "#FBE6CF", "#DDEBD3"          # column fills: local energy, learned response parameters, solved multipoles


def rbox(x, y, w, h, fc, ec=INK, lw=0.9, r=0.012):
    a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.004,rounding_size={r}", fc=fc, ec=ec, lw=lw))


def harrow(x0, x1, y, lw=1.1, color=INK):
    a.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>", mutation_scale=8, color=color, lw=lw))


# atoms
for k, y in ROW.items():
    rbox(0.012, y - 0.065, 0.085, 0.13, "white", r=0.004)
    a.text(0.0545, y, f"atom ${k}$\n$Z_{k},\\ \\mathbf{{R}}_{k}$", ha="center", va="center", fontsize=6.6, linespacing=1.3)
    harrow(0.10, 0.135, y)
a.text(0.0545, 0.48, "$\\vdots$", ha="center", va="center", fontsize=11)
# MACE: one message-passing network shared by all atoms
rbox(0.14, 0.21, 0.15, 0.73, "#F1F2F4")
a.text(0.215, 0.90, "MACE", ha="center", va="center", fontsize=7.5, weight="bold")
rng = [0.165, 0.215, 0.265]; ys = {0: [0.78, 0.67, 0.56, 0.45, 0.34], 1: [0.82, 0.71, 0.60, 0.49, 0.38, 0.30], 2: [0.78, 0.67, 0.56, 0.45, 0.34]}
for l in (0, 1):
    for y0 in ys[l]:
        for y1 in ys[l + 1]: a.plot([rng[l], rng[l + 1]], [y0, y1], color="#8A94A6", lw=0.3, zorder=1)
for l in range(3):
    for y0 in ys[l]: a.add_patch(Circle((rng[l], y0), 0.0075, fc="white", ec=INK, lw=0.6, zorder=2))
a.text(0.215, 0.245, "edges < $r_{max}$", ha="center", va="center", fontsize=5.6, color=MUTED)
# columns
rbox(0.335, 0.21, 0.062, 0.73, CB); rbox(0.435, 0.21, 0.105, 0.73, CO); rbox(0.625, 0.21, 0.085, 0.73, CG)
for k, y in ROW.items():
    harrow(0.295, 0.33, y + 0.035); a.plot([0.295, 0.43], [y - 0.035, y - 0.035], color=INK, lw=1.1, zorder=0); harrow(0.40, 0.43, y - 0.035)
    a.text(0.366, y, f"$E^{{loc}}_{k}$", ha="center", va="center", fontsize=8)
    a.text(0.4875, y, f"$\\chi_{k},\\ \\eta_{k}$\n$\\mathbf{{e}}_{k},\\ \\alpha_{k}$", ha="center", va="center", fontsize=7.4, linespacing=1.35)
    harrow(0.545, 0.62, y)
    a.text(0.6675, y, f"$q_{k},\\ \\mathbf{{p}}_{k}$", ha="center", va="center", fontsize=8)
for x in (0.366, 0.4875, 0.6675): a.text(x, 0.48, "$\\vdots$", ha="center", va="center", fontsize=11)
a.text(0.5825, 0.735, "variational\nsolve", ha="center", va="center", fontsize=6.6, weight="bold", linespacing=1.2)
a.text(0.5825, 0.48, "$\\min_{q,\\mathbf{p}}E$\n$\\sum_i q_i = q_{tot}$", ha="center", va="center", fontsize=6.0, linespacing=1.5)
# block arrows to the energies
a.add_patch(FancyArrow(0.366, 0.945, 0.0, 0.045, width=0.012, head_width=0.012, head_length=0.0, fc=CB, ec=INK, lw=0.8, length_includes_head=True))
a.add_patch(FancyArrow(0.36, 1.005, 0.455, 0.0, width=0.035, head_width=0.085, head_length=0.03, fc=CB, ec=INK, lw=0.8, length_includes_head=True, zorder=0))
a.add_patch(FancyArrow(0.715, 0.66, 0.10, 0.0, width=0.045, head_width=0.10, head_length=0.03, fc=CG, ec=INK, lw=0.8, length_includes_head=True))
a.text(0.76, 0.755, "Ewald", ha="center", va="center", fontsize=6.4, weight="bold")
rbox(0.82, 0.945, 0.085, 0.12, CB); a.text(0.8625, 1.005, "$\\sum_i E^{loc}_i$", ha="center", va="center", fontsize=8)
rbox(0.82, 0.595, 0.085, 0.13, CG); a.text(0.8625, 0.66, "$E^{elec}$", ha="center", va="center", fontsize=8.5)
rbox(0.935, 0.765, 0.058, 0.13, "#EDEEF0"); a.text(0.964, 0.83, "$E^{tot}$", ha="center", va="center", fontsize=8.5)
a.add_patch(FancyArrowPatch((0.908, 0.975), (0.945, 0.905), arrowstyle="-|>", mutation_scale=8, color=INK, lw=1.1))
a.add_patch(FancyArrowPatch((0.908, 0.69), (0.945, 0.76), arrowstyle="-|>", mutation_scale=8, color=INK, lw=1.1))
# chemical potential
harrow(0.715, 0.815, 0.36, color=GREEN)
a.text(0.765, 0.405, "$\\lambda=\\partial E/\\partial q_i$", ha="center", va="center", fontsize=6.0, color=GREEN)
rbox(0.82, 0.295, 0.10, 0.13, "#EAF5EE", ec=GREEN); a.text(0.87, 0.36, "$\\mu=\\varphi_{vac}-\\lambda$", ha="center", va="center", fontsize=7.2, color=GREEN)
# loss and update loop
a.plot([0.964, 0.964, 0.215], [0.76, 0.0, 0.0], color=INK, lw=1.3, solid_capstyle="round")
a.plot([0.87, 0.87], [0.29, 0.0], color=GREEN, lw=1.3)
a.add_patch(FancyArrowPatch((0.215, -0.005), (0.215, 0.205), arrowstyle="-|>", mutation_scale=10, color=INK, lw=1.3))
a.text(0.20, 0.10, "update", ha="right", va="center", fontsize=6.6, weight="bold")
a.text(0.245, 0.10, "Loss $=\\ w_E\\left(\\frac{E^{DFT}-E^{tot}}{N}\\right)^2+\\ \\frac{w_F}{3N}\\sum_{j}\\left|\\mathbf{F}^{DFT}_j-\\mathbf{F}^{tot}_j\\right|^2$", ha="left", va="center", fontsize=7.6,
       bbox=dict(fc="white", ec="none", pad=1.5))
a.text(0.625, 0.10, "$+\\ w_\\mu\\left(\\frac{\\mu^{DFT}-\\mu}{0.1\\ \\mathrm{eV}}\\right)^2$", ha="left", va="center", fontsize=7.6, color=GREEN, bbox=dict(fc="white", ec="none", pad=1.5))
a.text(0.745, 0.10, "isolated charged\nsubsystems", ha="left", va="center", fontsize=5.6, color=GREEN, linespacing=1.2, bbox=dict(fc="white", ec="none", pad=1.0))
a.set_ylim(-0.03, 1.08)
fig.savefig(os.path.join(H, "fig1_v10_concept.png"), dpi=300); fig.savefig(os.path.join(H, "fig1_v10_concept.pdf"))
print("saved")
