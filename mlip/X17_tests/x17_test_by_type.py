"""Per-config_type test E/F MAE of trained X17 states (diagnostic, no training). Usage: python x17_test_by_type.py state1.pt [...]"""
import copy, sys
import numpy as np, torch
from ase.io import read
from x17_common import build
from mace.tools import torch_geometric
from mace_scf.utils.load_data import load_train_valid_sets_from_xyz
args, device, model, _, _ = build(order=2)
a2 = copy.deepcopy(args); a2.valid_file = args.test_file
_, test_set, _, _, _ = load_train_valid_sets_from_xyz(a2, a2.config_type_weights)
at = read("/path/to/repo/mlip/training/x15_train/r1b/data/test.xyz", ":")
assert len(at) == len(test_set), (len(at), len(test_set))
types = [a.info.get("config_type", "?") for a in at]
for st in sys.argv[1:]:
    model.load_state_dict(torch.load(st, map_location=device)); model.eval()
    acc = {}
    for d, t in zip(test_set, types):
        b = next(iter(torch_geometric.dataloader.DataLoader(dataset=[d], batch_size=1, shuffle=False))).to(device)
        o = model(b.to_dict(), compute_force=True)
        n = len(b.positions)
        acc.setdefault(t, []).append((abs(float(o["energy"].detach()) - float(b.energy)) / n * 1000, float((o["forces"].detach() - b.forces).abs().mean()) * 1000))
    print(st, " | ".join(f"{t} (n={len(v)}): E {np.mean([x[0] for x in v]):.1f} F {np.mean([x[1] for x in v]):.1f}" for t, v in sorted(acc.items())), flush=True)
