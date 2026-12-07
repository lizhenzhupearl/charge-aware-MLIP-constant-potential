"""B2 labels and analysis (EXPERIMENTS 'B2-DFT ... PRE-REGISTRATION'). Inputs: planar/ from b2planar.sh, POSCARs.
For each charged isolated layer: W(q) = E_F - V(z_vac) with V = planar LOCPOT (G = 0 dropped, uniform background, the same
convention as the model's Ewald), z_vac = circular mean of the layer's atomic z + c/2 (as x17_eval.phi_vac).
Also: E(q) fit -> dE/dq vs E_F (Janak check), centroid of drho(q) = rho(q) - rho(0) relative to the layer centre,
and the background-corrected vacuum level (parabola removed) for the physical work function.
Writes b2_labels.json (training labels: W_label = E_F - V(z_vac), the model counterpart is phi_vac - mu)."""
import glob, json, os, re
import numpy as np
from ase.io import read
H = os.path.dirname(os.path.abspath(__file__)); P = os.path.join(H, "planar")
X4 = os.path.join(H, "..", "X4_validation")
cm = lambda v, c: (np.angle(np.mean(np.exp(2j * np.pi * v / c))) / (2 * np.pi) * c) % c


def load(t):
    V = np.loadtxt(f"{P}/{t}.V"); rho = np.loadtxt(f"{P}/{t}.rho")
    hdr = open(f"{P}/{t}.V").readline(); c = float(re.search(r"c=([\d.]+)", hdr).group(1)); vol = float(re.search(r"V=([\d.]+)", hdr).group(1))
    ef = float(open(f"{P}/{t}.efermi").read().split()[2]); E = float(open(f"{P}/{t}.toten").read().split()[4])
    return V, rho, c, vol, ef, E


rows = []
for f in sorted(glob.glob(f"{P}/*.V")):
    t = os.path.basename(f)[:-2]
    comp, layer, D, qs = t.split("_"); q = float(qs[1:])
    src = os.path.join(H, t) if q != 0 else os.path.join(X4, comp, f"{D}_{layer}")
    at = read(os.path.join(src, "POSCAR"))
    V, rho, c, vol, ef, E = load(t)
    nz = len(V); z = np.arange(nz) * c / nz; A = vol / c
    zc = cm(at.positions[:, 2] % c, c); zv = (zc + c / 2) % c
    Wraw = ef - float(np.interp(zv, z, V, period=c))
    Fc = ef - float(np.interp(zc, z, V, period=c))                 # E_F relative to the potential at the layer centre
    rows.append(dict(tag=t, comp=comp, layer=layer, D=D, q=q, E=E, E_F=ef, W_label=Wraw, F_centre=Fc, zc=zc, c=c, A=A))
lab = {r["tag"]: r for r in rows}
# per layer: E(q) fit, Janak check, drho centroid
summ = {}
for (comp, layer, D) in sorted({(r["comp"], r["layer"], r["D"]) for r in rows}):
    rs = sorted([r for r in rows if (r["comp"], r["layer"], r["D"]) == (comp, layer, D)], key=lambda r: r["q"])
    if len(rs) < 4:
        continue
    q = np.array([r["q"] for r in rs]); E = np.array([r["E"] for r in rs]); W = np.array([r["W_label"] for r in rs]); ef = np.array([r["E_F"] for r in rs])
    cE = np.polyfit(q, E, 3); dEdq = np.polyval(np.polyder(cE), q)
    # Janak: dE/dq (q = electrons removed) = -E_F(as in VASP reference)
    jan = float(np.max(np.abs(dEdq + ef)))
    cW = np.polyfit(q, W, 2)
    r0 = [r for r in rs if r["q"] == 0.0][0]; rho0 = np.loadtxt(f"{P}/{r0['tag']}.rho")
    cent = {}
    for r in rs:
        if r["q"] == 0.0:
            continue
        drho = np.loadtxt(f"{P}/{r['tag']}.rho") - rho0          # e / A^3 * vol? (CHGCAR = rho * V): convert below
        drho = drho / (r["A"] * r["c"])                           # CHGCAR stores rho*V_cell -> electrons per A^3
        nz = len(drho); zz = np.arange(nz) * r["c"] / nz
        u = (zz - r["zc"] + r["c"] / 2) % r["c"] - r["c"] / 2       # signed distance from the layer centre
        w = drho * r["A"] * r["c"] / nz                             # electrons per slice
        cent[r["q"]] = dict(dN=float(w.sum()), first_moment_abs=float((np.abs(u) * w).sum() / w.sum()))
    summ[f"{comp}_{layer}_{D}"] = dict(q=q.tolist(), E_fit=cE.tolist(), W=W.tolist(), W_fit=cW.tolist(), dW_dq_at0=float(cW[1]),
                                        janak_max_dev_eV=jan, centroid=cent)
    print(f"{comp:8s} {layer:7s} {D}: W(0) {np.polyval(cW, 0):+.3f} eV  dW/dq {cW[1]:+.3f} V/e  curvature {2 * cW[0]:+.3f}  Janak max dev {1000 * jan:.0f} meV")
# check (ii): intrinsic Fermi shift X(q) = F_centre(q) - F_centre(0), D15 vs D30 cell (La4O4)
chk = {}
for qq in (-0.15, 0.15):
    X = {}
    for D in ("D+15.00", "D+30.00"):
        r = lab.get(f"LaFeAsO_cation_{D}_q{qq:+.2f}"); r0 = lab.get(f"LaFeAsO_cation_{D}_q+0.00")
        if r and r0: X[D] = r["F_centre"] - r0["F_centre"]
    if len(X) == 2:
        chk[qq] = dict(X_D15=X["D+15.00"], X_D30=X["D+30.00"], diff_meV=1000 * (X["D+15.00"] - X["D+30.00"]))
        print(f"check (ii) q {qq:+.2f}: X D15 {X['D+15.00']:+.4f}  D30 {X['D+30.00']:+.4f}  diff {1000 * (X['D+15.00'] - X['D+30.00']):+.0f} meV")
# check (iii): W_cat(0) - W_an(0) vs X4 Delta mu_iso (E_F - V_vac convention: Delta mu = W_an - W_cat ... reported both ways)
for comp, dm in (("LaFeAsO", 1.589), ("CaFeAsF", 1.255)):
    c0, a0 = lab.get(f"{comp}_cation_D+30.00_q+0.00"), lab.get(f"{comp}_anion_D+30.00_q+0.00")
    if c0 and a0:
        print(f"check (iii) {comp}: W_cat(0) - W_an(0) = {c0['W_label'] - a0['W_label']:+.3f} eV  (X4 Delta mu_iso {dm})")
        chk[comp] = c0["W_label"] - a0["W_label"]
json.dump(dict(labels=lab, summary=summ, checks=chk), open(os.path.join(H, "b2_labels.json"), "w"), indent=1)
