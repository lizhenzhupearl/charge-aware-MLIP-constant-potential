"""S1 sign-degeneracy test (EXPERIMENTS 2026-11-10 pre-registration). Usage: python x17_sign_test.py state.pt [...]"""
import copy, os, sys
import torch
from x17_common import build
from mace.tools import torch_geometric
args, device, model, train_set, valid_set = build(seed=2026101902, order=2, r_max=float(os.environ.get("X17_RMAX", 7.5)))
loader = torch_geometric.dataloader.DataLoader(dataset=valid_set, batch_size=10, shuffle=False)
print("chi readouts:", [type(b).__name__ for b in model.m.enegs_readouts], [[n for n, _ in b.named_parameters()] for b in model.m.enegs_readouts])
print("e readouts:  ", [type(b).__name__ for b in model.e_readouts], [[n for n, _ in b.named_parameters()] for b in model.e_readouts])


def run(m, qtot):
    E, F, X, MU = [], [], [], []
    for b in loader:
        d = b.to(device).to_dict(); ng = d["ptr"].numel() - 1
        d["total_charge"] = torch.full((ng,), qtot, dtype=d["positions"].dtype, device=device)
        o = m(d, training=False, compute_force=True)
        E.append(o["energy"].detach()); F.append(o["forces"].detach()); X.append(o["density_coefficients"].detach()); MU.append(o["fermi_level"].detach())
    return torch.cat(E), torch.cat(F), torch.cat(X), torch.cat(MU)


class Flip(torch.nn.Module):                       # (i) functional level: chi, e negated after the readouts
    def __init__(s, m): super().__init__(); s.m0 = m
    def __call__(s, *a, **k):
        sp = s.m0.site_parameters
        s.m0.site_parameters = lambda data, pos: (lambda r: (r[0], -r[1], r[2], -r[3], r[4]))(sp(data, pos))
        try: return s.m0(*a, **k)
        finally: s.m0.site_parameters = sp


def param_flip(m):                                 # (ii) parameter level: negate the last parametrised layer of each chi / e readout
    m2 = copy.deepcopy(m); ok = True
    for blk in list(m2.m.enegs_readouts) + list(m2.e_readouts):
        name, p = list(blk.named_parameters())[-1]          # linear.weight / linear_2.weight: output layer, no bias, nothing after it
        assert name in ("linear.weight", "linear_2.weight"), name
        with torch.no_grad(): p.neg_()
    return m2, ok


for S in sys.argv[1:]:
    model.load_state_dict(torch.load(S, map_location=device)); model.eval(); print("==", S, "n graphs", len(valid_set))
    E0, F0, X0, M0 = run(model, 0.0); fl = Flip(model); m2, ok = param_flip(model); m2.eval()
    for name, f in (("(i) functional", fl), ("(ii) parameters" + ("" if ok else " [tail not linear]"), m2)):
        E1, F1, X1, M1 = run(f, 0.0)
        print(f"  {name:28s} q_tot 0   : max|dE| {float((E1 - E0).abs().max()):.2e} eV  max|dF| {float((F1 - F0).abs().max()):.2e} eV/A  "
              f"max|x_flip + x| {float((X1 + X0).abs().max()):.2e}  max|mu_flip + mu| {float((M1 + M0).abs().max()):.2e}  (max|x| {float(X0.abs().max()):.3f}, mean|mu| {float(M0.abs().mean()):.3f})")
        Ep, _, _, _ = run(model, 0.15); Em, _, _, _ = run(model, -0.15); E1p, _, _, _ = run(f, 0.15)
        print(f"  {name:28s} q_tot +0.15: min|dE| {1000 * float((E1p - Ep).abs().min()):.1f} meV  max|dE| {1000 * float((E1p - Ep).abs().max()):.1f} meV  "
              f"max|E_flip(+0.15) - E(-0.15)| {float((E1p - Em).abs().max()):.2e} eV")
