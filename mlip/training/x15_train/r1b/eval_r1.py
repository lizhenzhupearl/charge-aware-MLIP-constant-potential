"""X15 R1 evaluation = eval_r0.py (identical O1-O8 definitions) + the M2 convention-(A) diagnostic (protocol s15):
per X2/X4 gap D, the model's INDUCED per-gap pairs P_A = M_cat,up + M_an,lo and P_B = -(M_an,up + M_cat,lo) from the
SPATIAL half-layer moments (Gaussian sigma 1.5 A cut at the layer centres; same formula as x15_r1_m2.spatial_half_moments)
vs the label P_ref = (Q_ind/2)(h_c + h_a + delta_ind), and delta_P = 2 <P>/Q_ind,model - (h_c + h_a), which must equal
delta_phi (O4) for the symmetric stacks (consistency check of the convention on the trained model).
Usage: python eval_r1.py <model> [out.json]
X15 R0 evaluation against the pre-registered oracle (protocol sections 6 and 14). No training.

Every config is evaluated one at a time through the same path as training (FixedPointWrapper, mode linearize_solve,
M1 Anderson forward, 50 steps, tol 1e-6, constant charge); the Anderson status/steps of each call are recorded (O6).
DFT references (X4/X4b, copied in f1_form_test.py and EXPERIMENTS.md): Q_ind, delta_ind (Delta rho), Delta mu_iso
(isolated layers, vacuum referenced). DFT E_int is recomputed here from the raw OUTCAR energies.

Model-side definitions (same as X14-F1, f1_form_test.py):
  Q         = sum of model charges q_i over the cation layer of the stack (isolated layers are neutral -> = induced)
  induced   = stack multipoles - multipoles of the model's isolated cation / anion layers at the identical geometry
  delta_phi = g - 2 eps0 A Delta phi_ind / Q, Delta phi_ind = planar-averaged potential drop of the induced Gaussian
              charges + z-dipoles (sigma 1.5 A) between the cation- and anion-layer centres
  Delta mu  = (mu_V + phi_vac)_cation - (mu_V + phi_vac)_anion, isolated layers; mu_V = model Fermi level converted to
              volts with the calibration below; phi_vac = planar potential of the model multipoles at the vacuum midpoint
  Calibration: mu enters the field features exactly like a uniform potential (features_from_fermi_level); its
              feature per unit mu (r_mu) is compared with the feature per volt of the internal Coulomb potential (c_V),
              measured with zero-charge probe atoms between two charged planes against the analytic planar potential.
"""
import glob, json, os, sys
import numpy as np
import torch

sys.path.insert(0, "/path/to/repo/mlip/training/x15_tests")
torch.set_default_dtype(torch.float64)
import x15_patches as P
P.apply_all()
import mace.data
from mace.tools import AtomicNumberTable, torch_geometric
import mace_scf.data
from ase import Atoms
from ase.io import read
from mace_scf.electrostatics.fixed_point_options import validate_fixed_point_training_options
from mace_scf.utils.model_training_wrappers import FixedPointWrapper

FALLBACKS = []
_orig_unroll = FixedPointWrapper._forward_unroll_scf


def _count_unroll(self, *a, **k):
    FALLBACKS.append(1)
    return _orig_unroll(self, *a, **k)


FixedPointWrapper._forward_unroll_scf = _count_unroll

MODEL = sys.argv[1]
OUTJ = sys.argv[2] if len(sys.argv) > 2 else "r1_eval.json"
EPS0 = 5.5263494e-3   # e / (V A)
SIG = 1.5
CAT = {"LaFeAsO": ("La", "O"), "CaFeAsF": ("Ca", "F")}
DMU = {"LaFeAsO": 1.589, "CaFeAsF": 1.255}
QIND = {"LaFeAsO": {6: .279, 8: .215, 10: .168, 12: .136, 15: .104, 18: .083, 20: .073, 25: .056, 30: .045},
        "CaFeAsF": {6: .206, 8: .154, 10: .119, 12: .096, 15: .074, 18: .059, 20: .052, 25: .040, 30: .032}}
DIND = {"LaFeAsO": {6: 2.65, 8: 3.16, 10: 3.44, 12: 3.65, 15: 3.87, 18: 3.99, 20: 4.02, 25: 4.06, 30: 4.07},
        "CaFeAsF": {6: 2.27, 8: 2.78, 10: 3.06, 12: 3.25, 15: 3.40, 18: 3.46, 20: 3.48, 25: 3.50, 30: 3.51}}
EINT_F1 = {"LaFeAsO": dict(zip([6, 8, 10, 12, 15, 18, 20, 25, 30], [-956.3, -359.6, -185.2, -124.6, -85.8, -66.4, -57.8, -43.8, -35.1])),
           "CaFeAsF": dict(zip([6, 8, 10, 12, 15, 18, 20, 25, 30], [-668.4, -222.8, -106.5, -70.0, -48.2, -37.8, -33.3, -25.5, -20.8]))}
TEST_D = [18, 20, 25, 30]
SPLIT_OF = {nm: sp for sp in ("train", "valid", "test", "test_extrap") for nm in json.load(open("data/split_manifest.json"))[sp]}
ALL_D = [6, 8, 10, 12, 15, 18, 20, 25, 30]

model = torch.load(MODEL, map_location="cpu", weights_only=False).double()
model.eval()
ZT = AtomicNumberTable([int(z) for z in model.atomic_numbers])
R_MAX = float(model.r_max)
KS = mace.data.KeySpecification()
KS.update(info_keys={"total_charge": "total_charge", "fermi_level": "fermi_level", "external_field": "external_field"},
          arrays_keys={"molID": "molID"})
opts = validate_fixed_point_training_options(
    {"mode": "linearize_solve", "scf": {"num_scf_steps": 50, "scf_tolerance": 1e-6, "mixing_parameter": 0.1,
                                        "constant_charge": True, "initial_density": "local_guess",
                                        "initial_fermi_level": "from_data", "use_autograd_forces": True}})
WRAP = FixedPointWrapper(optimizer=None, output_args={"forces": True, "virials": False, "stress": False}, training_options=opts)


def prep(a):
    a = a.copy()
    a.info.update(total_charge=0.0, fermi_level=0.0, external_field=np.zeros(3))
    if "molID" not in a.arrays:
        a.arrays["molID"] = np.array([0 if s in ("La", "Ca", "O", "F") else 1 for s in a.get_chemical_symbols()])
    return a


def batch_of(a):
    d = mace_scf.data.ExtAtomicData.from_config(mace.data.config_from_atoms(prep(a), key_specification=KS), z_table=ZT,
                                                 cutoff=R_MAX, atomic_multipoles_max_l=1, heads=["Default"])
    loader = torch_geometric.dataloader.DataLoader(dataset=[d], batch_size=1, shuffle=False, drop_last=False)
    return next(iter(loader)).to_dict()


def run(a):
    nfb = len(FALLBACKS)
    bd = batch_of(a)
    out = WRAP(model, bd, training=False)
    info = dict(P.converge_constant_charge_anderson.last_info)
    dens = out["density_coefficients"].detach().numpy()
    return dict(E=float(out["energy"].detach().sum()), F=out["forces"].detach().numpy(), q=dens[:, 0].copy(), dz=dens[:, 2].copy(),
                mu=float(out["fermi_level"].detach().reshape(-1)[0]), status=info.get("status"), steps=info.get("steps"),
                fallback=len(FALLBACKS) > nfb)


# ------------------------------------------------------------------ calibration of mu (feature units) -> volts
def calibrate():
    cell = np.diag([5.76, 5.69, 38.7]); xy = [(0.25, 0.25), (0.75, 0.75), (0.25, 0.75), (0.75, 0.25)]
    pos, sym = [], []
    for z0, el in ((5.0, "La"), (25.0, "As")):
        for x, y in xy:
            pos.append([x * 5.76, y * 5.69, z0]); sym.append(el)
    zp = np.arange(9.0, 21.1, 1.0)
    for z in zp:
        pos.append([0.5 * 5.76, 0.5 * 5.69, z]); sym.append("O")
    at = Atoms(sym, positions=pos, cell=cell, pbc=True)
    bd = batch_of(at)
    ls = model.local_part(bd)
    n = len(at)
    dens = torch.zeros((n, 4))
    dens[:4, 0] = 0.25; dens[4:8, 0] = -0.25
    ff = model.electric_potential_descriptor.forward_dynamic(cache=ls.electrostatics_cache, source_feats=dens)
    ff = ff.detach().numpy()
    # analytic planar potential (V) of the Gaussian sheets, k=0 removed (same as F1)
    c = 38.7; A = 5.76 * 5.69; nz = 8000; z = np.arange(nz) * c / nz; nn = np.zeros(nz)
    for zi, qi in ((5.0, 1.0), (25.0, -1.0)):
        for k in (-1, 0, 1):
            u = z - zi - k * c; nn += qi * np.exp(-0.5 * (u / SIG) ** 2) / (np.sqrt(2 * np.pi) * SIG)
    nn /= A
    G = 2 * np.pi * np.fft.fftfreq(nz, d=c / nz); nk = np.fft.fft(nn); ph = np.zeros_like(nk); ph[1:] = nk[1:] / G[1:] ** 2 / EPS0
    phi = np.real(np.fft.ifft(ph)); Vp = np.interp(zp, z, phi)
    nw = ff.shape[1] // 4                      # l=0 entries come first, one per receiver width
    fmu = model.features_from_fermi_level(bd["batch"], ls.positions, torch.ones(1)).detach().numpy()[0]
    res = []
    for w in range(nw):
        kV = np.polyfit(Vp, ff[8:, w], 1)
        res.append(dict(width_index=w, feat_per_volt=float(kV[0]), offset=float(kV[1]), feat_per_mu=float(fmu[w]),
                        mu_to_volt=float(fmu[w] / kV[0]),
                        lin_resid=float(np.max(np.abs(np.polyval(kV, Vp) - ff[8:, w])) / max(1e-12, np.ptp(ff[8:, w])))))
    return res


cal = calibrate()
MU2V = float(np.mean([r["mu_to_volt"] for r in cal]))


# ------------------------------------------------------------------ planar electrostatics helpers (from F1)
def planar_phi(atoms, q, d, nz=8000):
    c = atoms.cell.lengths()[2]; A = np.linalg.norm(np.cross(atoms.cell[0], atoms.cell[1]))
    z = np.arange(nz) * c / nz; zz = atoms.positions[:, 2] % c; n = np.zeros(nz)
    for zi, qi, di in zip(zz, q, d):
        for k in (-1, 0, 1):
            u = z - zi - k * c; g = np.exp(-0.5 * (u / SIG) ** 2) / (np.sqrt(2 * np.pi) * SIG)
            n += qi * g + di * (u / SIG ** 2) * g
    n /= A
    G = 2 * np.pi * np.fft.fftfreq(nz, d=c / nz); nk = np.fft.fft(n); ph = np.zeros_like(nk); ph[1:] = nk[1:] / G[1:] ** 2 / EPS0
    return z, np.real(np.fft.ifft(ph))


cm = lambda v, c: (np.angle(np.mean(np.exp(2j * np.pi * v / c))) / (2 * np.pi) * c) % c


def phi_vac(atoms, q, d):
    c = atoms.cell.lengths()[2]; z, phi = planar_phi(atoms, q, d)
    return float(np.interp((cm(atoms.positions[:, 2] % c, c) + c / 2) % c, z, phi))


def gap_and_delta(atoms, comp, dq, dd):
    c = atoms.cell.lengths()[2]; A = np.linalg.norm(np.cross(atoms.cell[0], atoms.cell[1]))
    zz = atoms.positions[:, 2] % c
    iscat = np.array([x in CAT[comp] for x in atoms.get_chemical_symbols()])
    zc, za = cm(zz[iscat], c), cm(zz[~iscat], c); rel = lambda v, z0: (v - z0 + c / 2) % c - c / 2
    rc, ra = rel(zz[iscat], zc), rel(zz[~iscat], za); g = ((za + ra.min()) - (zc + rc.max())) % c
    z, phi = planar_phi(atoms, dq, dd)
    dphi = float(np.interp(zc, z, phi) - np.interp(za, z, phi))
    Q = float(dq[iscat].sum())
    return g, dphi, Q, (g - 2 * EPS0 * A * dphi / Q if abs(Q) > 1e-12 else float("nan")), A


from math import erf as _erf
_Phi = lambda x: 0.5 * (1 + np.vectorize(_erf)(x / np.sqrt(2)))
_phi = lambda x: np.exp(-x * x / 2) / np.sqrt(2 * np.pi)


def pair_diag(atoms, comp, dq, dd):
    """spatial induced half moments -> per-gap pairs; returns P_A, P_B, h_c, h_a"""
    c = atoms.cell.lengths()[2]; zz = atoms.positions[:, 2] % c
    iscat = np.array([x in CAT[comp] for x in atoms.get_chemical_symbols()]); mom = {}
    for name, m in (("cat", iscat), ("an", ~iscat)):
        z0 = cm(zz[m], c); r = (zz[m] - z0 + c / 2) % c - c / 2; t = r / SIG
        mom[name] = (float(np.sum(dq[m] * (r * _Phi(-t) - SIG * _phi(t)) + dd[m] * _Phi(-t))),
                     float(np.sum(dq[m] * (r * _Phi(t) + SIG * _phi(t)) + dd[m] * _Phi(t))), r)
    PA = mom["cat"][1] + mom["an"][0]; PB = -(mom["an"][1] + mom["cat"][0])
    return PA, PB, float(mom["cat"][2].max()), float(-mom["an"][2].min())


# ------------------------------------------------------------------ O7: validation (held-out rattled) + test stacks
def ef_errors(path):
    rows = []
    for a in read(path, ":"):
        r = run(a)
        n = len(a)
        rows.append(dict(name=a.info["name"], ctype=a.info["config_type"], n=n, dE=(r["E"] - a.info["REF_energy"]) / n,
                         dF=np.abs(r["F"] - a.arrays["REF_forces"]).ravel().tolist(), status=r["status"], steps=r["steps"],
                         fallback=r["fallback"]))
    return rows


def summarize(rows, sel=lambda r: True):
    rr = [r for r in rows if sel(r)]
    if not rr:
        return None
    dE = np.array([r["dE"] for r in rr]); dF = np.concatenate([r["dF"] for r in rr])
    return dict(n=len(rr), mae_e_meV_atom=float(1000 * np.mean(np.abs(dE))), rmse_e_meV_atom=float(1000 * np.sqrt(np.mean(dE ** 2))),
                mae_f_meV_A=float(1000 * np.mean(dF)), rmse_f_meV_A=float(1000 * np.sqrt(np.mean(dF ** 2))),
                max_steps=int(max(r["steps"] for r in rr)), not_converged=sum(r["status"] != "converged" for r in rr),
                fallbacks=sum(r["fallback"] for r in rr))


val_rows = ef_errors("data/valid.xyz")
test_rows = ef_errors("data/test.xyz")
extrap_rows = ef_errors("data/test_extrap.xyz")
train_rows = ef_errors("data/train.xyz")
for rows in (val_rows, test_rows, extrap_rows, train_rows):
    for r in rows:
        r.pop("dF_list", None)
O7 = {"valid_all": summarize(val_rows), "valid_bulk": summarize(val_rows, lambda r: r["ctype"] == "bulk"),
      "valid_sep_and_iso": summarize(val_rows, lambda r: r["ctype"] != "bulk"),
      "test_all": summarize(test_rows), "test_bulk": summarize(test_rows, lambda r: r["ctype"] == "bulk"),
      "test_sep_and_iso": summarize(test_rows, lambda r: r["ctype"] != "bulk"),
      "test_extrap_stacks": summarize(extrap_rows, lambda r: r["ctype"] == "x2stack"),
      "test_extrap_all": summarize(extrap_rows), "train_all": summarize(train_rows)}

# ------------------------------------------------------------------ physics oracle on the X2/X4 gap series
RAW = "raw"


def dft_E(d):
    import re
    t = open(f"{d}/OUTCAR").read()
    return float(re.findall(r"free  energy   TOTEN\s+=\s+([-\d.]+)", t)[-1])


phys = {}
for comp in CAT:
    rows = []
    for D in ALL_D:
        sd = f"{RAW}/X2_physics_probe/{comp}/D{D:+06.2f}"
        st = read(f"{sd}/POSCAR")
        iscat = np.array([x in CAT[comp] for x in st.get_chemical_symbols()])
        ic, ia = np.where(iscat)[0], np.where(~iscat)[0]
        cat_at, an_at = st[list(ic)], st[list(ia)]
        # the X4 isolated-layer POSCARs must be the same geometry as the stack subsets
        for tag, sub in (("cation", cat_at), ("anion", an_at)):
            p = read(f"{RAW}/X4_validation/{comp}/D{D:+06.2f}_{tag}/POSCAR")
            assert p.get_chemical_formula() == sub.get_chemical_formula()
            dd = np.array([[np.min(np.linalg.norm(((x - p.get_scaled_positions()) - np.round(x - p.get_scaled_positions())) @ p.cell.array, axis=1))]
                           for x in sub.get_scaled_positions()])
            assert dd.max() < 1e-4 and np.abs(p.cell.array - sub.cell.array).max() < 1e-6, (comp, D, tag)
        rs, rc_, ra_ = run(st), run(cat_at), run(an_at)
        dq = rs["q"].copy(); dd_ = rs["dz"].copy()
        dq[ic] -= rc_["q"]; dd_[ic] -= rc_["dz"]; dq[ia] -= ra_["q"]; dd_[ia] -= ra_["dz"]
        g, dphi, Qind, delta_phi, A = gap_and_delta(st, comp, dq, dd_)
        PA, PB, h_c, h_a = pair_diag(st, comp, dq, dd_)
        P_ref = 0.5 * QIND[comp][D] * (h_c + h_a + DIND[comp][D])
        delta_P = 2 * 0.5 * (PA + PB) / Qind - (h_c + h_a) if abs(Qind) > 1e-12 else float("nan")
        Qstack = float(rs["q"][ic].sum())
        sp = {}
        for s in sorted(set(st.get_chemical_symbols())):
            m = np.array(st.get_chemical_symbols()) == s
            sp[s] = float(dq[m].sum())
        mu_c = MU2V * rc_["mu"] + phi_vac(cat_at, rc_["q"], rc_["dz"])
        mu_a = MU2V * ra_["mu"] + phi_vac(an_at, ra_["q"], ra_["dz"])
        Eint_m = 1000 * (rs["E"] - rc_["E"] - ra_["E"])
        Eint_d = 1000 * (dft_E(sd) - dft_E(f"{RAW}/X4_validation/{comp}/D{D:+06.2f}_cation") - dft_E(f"{RAW}/X4_validation/{comp}/D{D:+06.2f}_anion"))
        rows.append(dict(D=D, g=g, split="test" if D in TEST_D else "train", data_split=SPLIT_OF.get(sd[len(RAW) + 1:], "absent"), Q=Qstack, Q_induced=Qind, Q_dft=QIND[comp][D],
                         Q_ratio=Qstack / QIND[comp][D], delta_phi=delta_phi, delta_dft=DIND[comp][D], dphi_ind=dphi,
                         species_induced_over_Q={k: v / Qstack if abs(Qstack) > 1e-12 else float("nan") for k, v in sp.items()},
                         O5=max(abs(v) for v in sp.values()) / abs(Qstack) if abs(Qstack) > 1e-12 else float("inf"),
                         mu_stack=rs["mu"], mu_cat=rc_["mu"], mu_an=ra_["mu"], dmu_model=mu_c - mu_a, dmu_dft=DMU[comp],
                         Q_iso_cat=float(rc_["q"].sum()), Q_iso_an=float(ra_["q"].sum()),
                         Eint_model_meV=Eint_m, Eint_dft_meV=Eint_d, Eint_F1_table=EINT_F1[comp][D],
                         Eint_rel_err=(Eint_m - Eint_d) / abs(Eint_d),
                         scf=[(x["status"], x["steps"], x["fallback"]) for x in (rs, rc_, ra_)],
                         M2_PA=PA, M2_PB=PB, M2_Pref=P_ref, M2_P_ratio=0.5 * (PA + PB) / P_ref, M2_delta_P=delta_P,
                         M2_deltaP_minus_deltaphi=delta_P - delta_phi, h_c=h_c, h_a=h_a,
                         E_stack_err_meV_atom=1000 * (rs["E"] - dft_E(sd)) / len(st)))
    phys[comp] = rows

# ------------------------------------------------------------------ oracle table
def tf(x):
    return "PASS" if x else "FAIL"


oracle = {}
for comp, rows in phys.items():
    T = [r for r in rows if r["split"] == "test"]
    G9 = [r for r in rows if r["g"] >= 9.0]
    o = {}
    o["O1"] = dict(values={r["D"]: round(r["Q_ratio"], 3) for r in T}, pass_=all(abs(r["Q_ratio"] - 1) <= 0.10 for r in T))
    dm = [r["dmu_model"] for r in rows]
    o["O2"] = dict(values={r["D"]: round(r["dmu_model"], 3) for r in rows}, dft=DMU[comp],
                   pass_=all(abs(r["dmu_model"] / DMU[comp] - 1) <= 0.15 for r in T))
    o["O3"] = dict(values={r["D"]: (round(r["Eint_model_meV"], 1), round(r["Eint_dft_meV"], 1), round(r["Eint_rel_err"], 3)) for r in G9},
                   pass_=all(abs(r["Eint_rel_err"]) <= 0.10 for r in G9))
    o["O4"] = dict(values={r["D"]: (round(r["delta_phi"], 2), r["delta_dft"]) for r in rows if r["g"] >= 7.8},
                   pass_=all(abs(r["delta_phi"] - r["delta_dft"]) <= 0.5 for r in rows if r["g"] >= 7.8))
    o["O5"] = dict(values={r["D"]: round(r["O5"], 2) for r in T}, pass_=all(r["O5"] <= 2 for r in T))
    o["O6"] = dict(values={r["D"]: r["scf"] for r in T},
                   pass_=all(s == "converged" and n <= 50 and not fb for r in T for (s, n, fb) in r["scf"]))
    o["M2_pair_diag"] = dict(values={r["D"]: dict(split=r["data_split"], P_ratio=round(r["M2_P_ratio"], 3), PA=round(r["M2_PA"], 5),
                                                PB=round(r["M2_PB"], 5), Pref=round(r["M2_Pref"], 5), delta_P=round(r["M2_delta_P"], 3),
                                                delta_phi=round(r["delta_phi"], 3), delta_dft=r["delta_dft"]) for r in rows},
                             note="diagnostic, not an oracle; delta_P must equal delta_phi (convention A consistency)",
                             max_abs_deltaP_minus_deltaphi=max(abs(r["M2_deltaP_minus_deltaphi"]) for r in rows))
    o["O8"] = dict(values={r["D"]: (r["Q_iso_cat"], r["Q_iso_an"]) for r in rows},
                   pass_=all(abs(r["Q_iso_cat"]) <= 0.02 and abs(r["Q_iso_an"]) <= 0.02 for r in rows))
    oracle[comp] = o
# O7 is judged on the held-out in-distribution test split (never used for early stopping); valid is reported only.
oracle["O7"] = dict(test_bulk=O7["test_bulk"], test_all=O7["test_all"], valid_all=O7["valid_all"],
                    pass_=O7["test_all"]["mae_e_meV_atom"] <= 2 and O7["test_all"]["mae_f_meV_A"] <= 50)
oracle["O6_all_test_extrap_xyz"] = O7["test_extrap_all"]

out = dict(model=MODEL, calibration=cal, mu_to_volt=MU2V, O7=O7, phys=phys, oracle=oracle,
           n_fallbacks_eval=len(FALLBACKS),
           val_rows=[{k: v for k, v in r.items() if k != "dF"} for r in val_rows],
           test_rows=[{k: v for k, v in r.items() if k != "dF"} for r in test_rows],
           test_extrap_rows=[{k: v for k, v in r.items() if k != "dF"} for r in extrap_rows])
json.dump(out, open(OUTJ, "w"), indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x))
print(json.dumps({"calibration": cal, "O7": O7, "oracle": oracle}, indent=1, default=str))
