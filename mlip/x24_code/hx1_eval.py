"""H-X1: per-compound test E (meV/atom) and F (meV/A) MAE of a trained run on mlip/x24/data/test.xyz.
Usage (from the run's config dir, X17_CFG set): python hx1_eval.py <run dir> <seed> <out json>. Evaluation only."""
import sys, os, json, numpy as np, torch
sys.path.insert(0, "/path/to/repo/mlip/training/x17")
from ase.io import read
from x17_common import build
import x17_eval as EV
import mace.data, mace_scf.data
from mace.tools import torch_geometric
run, seed, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
only = sys.argv[4].split(",") if len(sys.argv) > 4 else None
args, device, model, _, _ = build(seed=seed, order=2, r_max=7.5)
model.load_state_dict(torch.load(os.path.join(run, "final_ema_state.pt"), map_location=device)); model.eval()
rows = []
for a in read("/path/to/repo/mlip/training/x24/data/test.xyz", ":"):
    if only and a.info["compound"] not in only: continue
    Eref, Fref = a.info["REF_energy"], a.arrays["REF_forces"]
    d = mace_scf.data.ExtAtomicData.from_config(mace.data.config_from_atoms(a, key_specification=EV.KS), z_table=EV._zt(model),
                                                 cutoff=float(model.m.r_max), atomic_multipoles_max_l=1, heads=["Default"])
    bd = next(iter(torch_geometric.dataloader.DataLoader(dataset=[d], batch_size=1, shuffle=False))).to(device).to_dict()
    o = model(bd, compute_force=True)
    E = float(o["energy"].detach()); F = o["forces"].detach().cpu().numpy()
    rows.append(dict(name=a.info["name"], comp=a.info["compound"], n=len(a), dE=(E - Eref) / len(a) * 1000, dF=np.abs(F - Fref).mean() * 1000, nF=F.size))
res = {}
for c in sorted({r["comp"] for r in rows}) + ["ALL"]:
    rr = [r for r in rows if c == "ALL" or r["comp"] == c]
    res[c] = dict(n=len(rr), E_mae=float(np.mean([abs(r["dE"]) for r in rr])),
                  F_mae=float(sum(r["dF"] * r["nF"] for r in rr) / sum(r["nF"] for r in rr)))
json.dump(dict(per_comp=res, rows=rows), open(out, "w"), indent=1)
for c, v in res.items(): print(f"{os.path.basename(run)} {c:15s} n {v['n']:3d}  E {v['E_mae']:.2f} meV/atom  F {v['F_mae']:.1f} meV/A", flush=True)
