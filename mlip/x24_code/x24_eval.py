"""X24 evaluation of a trained model (protocol mlip/X24_extension_protocol.md §7). Methods = x17_eval.run / phi_vac, with the layer
taken from the atom INDEX (atoms 1-8 cation layer, 9-16 anion layer; make_x24_data.py convention).
  (a) training pairings (6 new): rigid stacks D = 6 ... 30 -> Q (model monopole sum on the cation layer), Delta mu from the isolated
      layers (W = phi_vac - mu at q = 0); DFT reference from dft/X24_extension/analysis/x24_checks.json (H-X2: D >= 18).
  (b) levels: W_model(q) for every labelled layer, held-out q = +0.15 against the label (H-X3).
  (c) evaluation pairings (valid / test): stacks and isolated layers at D = 6, 10, 15 from make_x24_eval.py -> predictions.
Usage: python x24_eval.py <run dir> [--sets train,levels,valid,test]. Writes <run dir>/x24_eval.json."""
import argparse, glob, json, os, sys
sys.path.insert(0, "/path/to/repo/mlip/training/x17")
import numpy as np, torch
from ase.io import read
from x17_common import build
import x17_eval as EV
import mace.data, mace_scf.data
from mace.tools import torch_geometric

ap = argparse.ArgumentParser(); ap.add_argument("run"); ap.add_argument("--sets", default="train,levels,valid")
ap.add_argument("--seed", type=int, default=2026101902); A = ap.parse_args()
G = "/path/to/repo/mlip/training/x24/geom"; LAB = "/path/to/repo/mlip/training/x24/labels/x24_b2_labels.json"
B2 = "/path/to/repo/dft/B2_charged_layers/b2_labels.json"
args, device, model, _, _ = build(seed=A.seed, order=2, r_max=7.5)
model.load_state_dict(torch.load(os.path.join(A.run, "final_ema_state.pt"), map_location=device)); model.eval()


def run(a, mol, q=0.0):
    a = a.copy(); a.info.update(total_charge=float(q), fermi_level=0.0, external_field=np.zeros(3)); a.arrays["molID"] = np.asarray(mol)
    d = mace_scf.data.ExtAtomicData.from_config(mace.data.config_from_atoms(a, key_specification=EV.KS), z_table=EV._zt(model),
                                                 cutoff=float(model.m.r_max), atomic_multipoles_max_l=1, heads=["Default"])
    bd = next(iter(torch_geometric.dataloader.DataLoader(dataset=[d], batch_size=1, shuffle=False))).to(device).to_dict()
    out = model(bd, compute_force=False); x = out["density_coefficients"].detach().cpu().numpy()
    return dict(E=float(out["energy"].detach()), q=x[:, 0].copy(), dz=x[:, 2].copy(), mu=float(out["fermi_level"].detach()))


def W(a, r):                       # model level, same convention as the label (x17_step3w: phi_vac - mu)
    return EV.phi_vac(a, r["q"], r["dz"]) - r["mu"]


def pair(st, ca, an):
    rs, rc, ra = run(st, [0] * 8 + [1] * 8), run(ca, [0] * 8), run(an, [1] * 8)
    return dict(Q=float(rs["q"][:8].sum()), dmu=W(ca, rc) - W(an, ra), W_cat=W(ca, rc), W_an=W(an, ra),
                Eint_meV=1000 * (rs["E"] - rc["E"] - ra["E"]))


res = {"run": A.run}
sets = A.sets.split(",")
if "train" in sets:
    ref = json.load(open("/path/to/repo/mlip/training/x24/labels/x24_checks.json"))
    out = {}
    for comp, v in ref.items():
        rows = []
        for r in v["stack"]:
            D = r["D"]; f = f"{G}/train/{comp}/scan/D{D:+06.2f}/POSCAR"
            if not os.path.exists(f) or "Q" not in r: continue          # dropped DFT points (Y2O2_Co2As2 D = 20, 30)
            st = read(f); p = pair(st, st[list(range(8))], st[list(range(8, 16))])
            rows.append(dict(D=D, Q=p["Q"], Q_dft=r["Q"], Q_ratio=p["Q"] / r["Q"], dmu=p["dmu"], dmu_dft=r["dmu"], Eint_meV=p["Eint_meV"]))
            print(f"train {comp:13s} D {D:4.0f}  Q {p['Q']:+.4f} / {r['Q']:+.4f} = {p['Q'] / r['Q']:.3f}   dmu {p['dmu']:+.3f} / {r['dmu']:+.3f}", flush=True)
        out[comp] = rows
    res["train_pairings"] = out
if "levels" in sets:
    out = {}
    for path in (B2, LAB):
        lab = json.load(open(path))["labels"]; d0 = os.path.dirname(path)
        for t, r in sorted(lab.items()):
            if r["D"] != "D+30.00" or r.get("exclude", False): continue
            if r["comp"] in ("LaFeAsO", "CaFeAsF"):
                src = os.path.join(d0, t) if r["q"] != 0 else os.path.join(d0, "..", "X4_validation", r["comp"], f"{r['D']}_{r['layer']}")
                a = read(os.path.join(src, "POSCAR"))
            else:
                a = read(os.path.join(d0, r["poscar"]))
            mol = [0 if r["layer"] == "cation" else 1] * len(a)
            rr = run(a, mol, q=r["q"]); w = W(a, rr)
            out[t] = dict(comp=r["comp"], layer=r["layer"], q=r["q"], W_model=w, W_label=r["W_label"], res=w - r["W_label"],
                          held_out=abs(r["q"] - 0.15) < 1e-6, excluded_q=abs(r["q"] + 0.30) < 1e-6)
    for t, r in out.items():
        if r["held_out"]: print(f"level held-out {t:40s} model {r['W_model']:+.3f}  label {r['W_label']:+.3f}  res {1000 * r['res']:+.0f} meV", flush=True)
    res["levels"] = out
for which in ("valid", "test"):
    if which not in sets: continue
    out = {}
    for comp in sorted(os.listdir(f"{G}/eval_{which}")):
        rows = []
        for D in (6, 10, 15):
            b = f"{G}/eval_{which}/{comp}/D{D:+06.2f}"
            p = pair(read(f"{b}_stack/POSCAR"), read(f"{b}_cation/POSCAR"), read(f"{b}_anion/POSCAR"))
            rows.append(dict(D=D, **p)); print(f"{which} {comp:13s} D {D:3d}  Q {p['Q']:+.4f}  dmu {p['dmu']:+.3f}", flush=True)
        out[comp] = rows
    res[f"{which}_pairings"] = out
json.dump(res, open(os.path.join(A.run, "x24_eval.json"), "w"), indent=1)
print("written", os.path.join(A.run, "x24_eval.json"))
