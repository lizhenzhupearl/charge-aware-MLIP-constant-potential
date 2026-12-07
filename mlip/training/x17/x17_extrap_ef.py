"""E/F MAE of trained X17 states on the extrapolation set (data/test_extrap.xyz: stacks and isolated layers at D = 18-30 A,
never in training). Evaluation only. Usage: X17_RMAX=<r> python x17_extrap_ef.py state.pt [state2.pt ...]"""
import copy, sys
import torch
from x17_common import build
from mace.tools import torch_geometric
from mace_scf.utils.load_data import load_train_valid_sets_from_xyz
args, device, model, _, _ = build(order=2)
a2 = copy.deepcopy(args); a2.valid_file = args.test_file.replace("test.xyz", "test_extrap.xyz")
_, ext, _, _, _ = load_train_valid_sets_from_xyz(a2, a2.config_type_weights)
for st in sys.argv[1:]:
    model.load_state_dict(torch.load(st, map_location=device)); model.eval()
    ae = af = ng = nf = 0.0
    for b in torch_geometric.dataloader.DataLoader(dataset=ext, batch_size=8, shuffle=False):
        b = b.to(device); o = model(b.to_dict(), compute_force=True); nat = (b.ptr[1:] - b.ptr[:-1]).to(o["energy"].dtype)
        ae += float(((o["energy"].detach() - b.energy.view(-1)) / nat).abs().sum()); ng += len(nat)
        af += float((o["forces"].detach() - b.forces).abs().sum()); nf += b.forces.numel()
    print(f"EXTRAP {st}: n={int(ng)}  E MAE {1000 * ae / ng:.2f} meV/atom  F MAE {1000 * af / nf:.2f} meV/A", flush=True)
