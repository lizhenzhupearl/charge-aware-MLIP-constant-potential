"""Step 3 diagnostic 1: per-config energy error and components (E_loc, E_site, E_Coul) for trained X17 states (no training).
Usage: python x17_decomp_err.py out.json state1.pt [state2.pt ...]"""
import copy, json, sys
import numpy as np, torch
from ase.io import read
from x17_common import build
from mace.tools import torch_geometric
from mace_scf.utils.load_data import load_train_valid_sets_from_xyz
OUT, STATES = sys.argv[1], sys.argv[2:]
args, device, model, train_set, _ = build(order=2)
a2 = copy.deepcopy(args); a2.valid_file = args.test_file
_, test_set, _, _, _ = load_train_valid_sets_from_xyz(a2, a2.config_type_weights)
D = "/path/to/repo/mlip/training/x15_train/r1b/data"
meta = {"train": read(f"{D}/train.xyz", ":"), "test": read(f"{D}/test.xyz", ":")}
sets = {"train": train_set, "test": test_set}
for k in sets: assert len(sets[k]) == len(meta[k]), k
res = {}
for st in STATES:
    model.load_state_dict(torch.load(st, map_location=device)); model.eval(); rows = []
    for split in ("train", "test"):
        for d, a in zip(sets[split], meta[split]):
            b = next(iter(torch_geometric.dataloader.DataLoader(dataset=[d], batch_size=1, shuffle=False))).to(device)
            o = model(b.to_dict(), compute_force=False)
            rows.append(dict(split=split, type=a.info.get("config_type"), comp=a.info.get("compound"), D=float(a.info.get("D", 0.0)),
                             c=float(a.cell.lengths()[2]), n=len(a), E_dft=float(b.energy), E=float(o["energy"].detach()),
                             E_loc=float(o["contributions"].sum().detach()), E_site=float(o["site_energy"].detach()),
                             E_coul=float(o["electrostatic_energy"].detach()), name=a.info.get("name")))
    res[st] = rows
    print("done", st, flush=True)
json.dump(res, open(OUT, "w"))
