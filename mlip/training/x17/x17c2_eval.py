"""C2 evaluation (protocol 'C2 MLIP training with error-source separation' §E), same methods as x17_eval.evaluate:
per ref stack D (labelled 6/8/10/15; test 12/18/20/25): Q/Q_DFT, delta (planar, x17_eval.gap_and_delta), Delta mu
(vacuum route), E_int vs DFT raw and corrected (§C); plus W(q) of the D10-cell charged slabs (OW: held-out q = +0.15).
Data: $X17C2_DIR/{c2_raw.json, C2_dft_analysis.json, e_curve.json, b2_labels_c2.json}."""
import json, os
import numpy as np
import mace.data, mace_scf.data
from mace.tools import torch_geometric
from ase import Atoms
import x17_eval as EV

DIR = os.environ.get("X17C2_DIR", "")
EV.CAT["AlPt"] = ("Al",)                                    # 'cation' layer = Al (donates electrons)
DMU_DFT = 1.571


def run_q(model, device, a, q=0.0):
    a = a.copy(); a.info.update(total_charge=float(q), fermi_level=0.0, external_field=np.zeros(3))
    a.arrays["molID"] = np.array([0 if s == "Al" else 1 for s in a.get_chemical_symbols()])
    d = mace_scf.data.ExtAtomicData.from_config(mace.data.config_from_atoms(a, key_specification=EV.KS), z_table=EV._zt(model),
                                                 cutoff=float(model.m.r_max), atomic_multipoles_max_l=1, heads=["Default"])
    bd = next(iter(torch_geometric.dataloader.DataLoader(dataset=[d], batch_size=1, shuffle=False))).to(device).to_dict()
    out = model(bd, compute_force=False)
    x = out["density_coefficients"].detach().cpu().numpy()
    return dict(E=float(out["energy"].detach()), q=x[:, 0].copy(), dz=x[:, 2].copy(), mu=float(out["fermi_level"].detach()),
                Ecoul=float(out["electrostatic_energy"].detach()), Esite=float(out["site_energy"].detach()))


def evaluate(model, device, b2path, verbose=True):
    model.eval()
    raw = json.load(open(os.path.join(DIR, "c2_raw.json"))); raw = {k[5:]: v for k, v in raw.items() if "error" not in v}
    an = {s["D"]: s for s in json.load(open(os.path.join(DIR, "C2_dft_analysis.json")))["stacks"]}
    corr = json.load(open(os.path.join(DIR, "e_curve.json")))["corrections_meV"]
    atoms = lambda k: Atoms(raw[k]["symbols"], positions=raw[k]["positions"], cell=raw[k]["cell"], pbc=True)
    rows = []
    for D in (6, 8, 10, 12, 15, 18, 20, 25):
        ks, ka, kp = f"ref_stack_D{D}", f"ref_isoAl_D{D}", f"ref_isoPt_D{D}"
        st = atoms(ks); ic = np.where(np.array(st.get_chemical_symbols()) == "Al")[0]; ip = np.where(np.array(st.get_chemical_symbols()) == "Pt")[0]
        rs, ra, rp = run_q(model, device, st), run_q(model, device, st[list(ic)]), run_q(model, device, st[list(ip)])
        dq, dd = rs["q"].copy(), rs["dz"].copy(); dq[ic] -= ra["q"]; dd[ic] -= ra["dz"]; dq[ip] -= rp["q"]; dd[ip] -= rp["dz"]
        g, dphi, Q, delta = EV.gap_and_delta(st, "AlPt", dq, dd)
        dmu = (EV.phi_vac(st[list(ic)], ra["q"], ra["dz"]) - ra["mu"]) - (EV.phi_vac(st[list(ip)], rp["q"], rp["dz"]) - rp["mu"])
        Ei = 1000 * (rs["E"] - ra["E"] - rp["E"])
        Ed = 1000 * (raw[ks]["TOTEN"] - raw[ka]["TOTEN"] - raw[kp]["TOTEN"])
        Edc = Ed - (corr.get(ks, 0.0) - corr.get(ka, 0.0) - corr.get(kp, 0.0))
        rows.append(dict(D=D, labelled=D in (6, 8, 10, 15), Q=float(rs["q"][ic].sum()), Q_dft=an[D]["Q"], Q_ratio=float(rs["q"][ic].sum()) / an[D]["Q"],
                         delta=delta, delta_dft=an[D]["delta"], dmu=dmu, dmu_dft=DMU_DFT, Eint=Ei, Eint_dft_raw=Ed, Eint_dft_corr=Edc,
                         ct_dft=an[D]["ct"], Eint_coul=1000 * (rs["Ecoul"] - ra["Ecoul"] - rp["Ecoul"]), Eint_site=1000 * (rs["Esite"] - ra["Esite"] - rp["Esite"])))
    W = []
    for r in json.load(open(b2path))["labels"]:
        a = Atoms(r["symbols"], positions=r["positions"], cell=r["cell"], pbc=True); o = run_q(model, device, a, r["q"])
        W.append(dict(el=r["el"], q=r["q"], W_dft=r["W"], W_model=EV.phi_vac(a, o["q"], o["dz"]) - o["mu"], held_out=abs(r["q"] - 0.15) < 1e-6))
    if verbose:
        print("== AlPt | D | Q/Q_DFT | delta (DFT) | dmu (DFT 1.571) | E_int model / DFT raw / DFT corr | coul / site")
        for r in rows:
            print(f"  {'L' if r['labelled'] else ' '}{r['D']:3d} | {r['Q_ratio']:.3f} | {r['delta']:.2f} ({r['delta_dft']:.2f}) | {r['dmu']:.3f} | "
                  f"{r['Eint']:8.1f} / {r['Eint_dft_raw']:8.1f} / {r['Eint_dft_corr']:8.1f} | {r['Eint_coul']:7.1f} / {r['Eint_site']:7.1f}")
        for w in W:
            print(f"  W {w['el']} q {w['q']:+.2f}{' (held out)' if w['held_out'] else ''}: model {w['W_model']:.3f}  DFT {w['W_dft']:.3f}  "
                  f"diff {1000 * (w['W_model'] - w['W_dft']):+.0f} meV")
    return dict(AlPt=rows, W=W)
