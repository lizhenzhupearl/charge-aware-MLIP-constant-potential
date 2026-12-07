"""Step A: thermodynamic consistency audit of trained X17-2 models (EXPERIMENTS 'Step A ... PRE-REGISTRATION').
Layer-charge-constrained minimisation: x(Q) = x0 + Q x1 (exact for X17-2), giving
  E(Q) = E0 - dmu_s Q + 1/2 Q^2 (1/C_es + 1/C_site),  1/C_es = x1.J.x1,  1/C_site = x1.H.x1,  dmu_s = -(b + A x0).x1.
Usage: python x17_audit.py out.json state1.pt [state2.pt ...]"""
import json, sys
import numpy as np
import torch
from ase.io import read
from x17_common import build
import x17_eval as EV

OUT, STATES = sys.argv[1], sys.argv[2:]
args, device, model, _, _ = build(order=2)


def graph(a):
    a = a.copy(); a.info.update(total_charge=0.0, fermi_level=0.0, external_field=np.zeros(3))
    a.arrays["molID"] = np.array([0 if s in ("La", "Ca", "O", "F") else 1 for s in a.get_chemical_symbols()])
    d = EV.mace_scf.data.ExtAtomicData.from_config(EV.mace.data.config_from_atoms(a, key_specification=EV.KS), z_table=EV._zt(model),
                                                     cutoff=float(model.m.r_max), atomic_multipoles_max_l=1, heads=["Default"])
    return next(iter(EV.torch_geometric.dataloader.DataLoader(dataset=[d], batch_size=1, shuffle=False))).to(device).to_dict()


def audit(st, iscat):
    bd = graph(st)
    pos = bd["positions"]; n = pos.shape[0]
    cell, pbc = bd["cell"][0:3], bd["pbc"][0:3]
    with torch.no_grad():
        _, chi, eta, ev, al = model.site_parameters(bd, pos)
    x0 = torch.zeros(n, 4, dtype=pos.dtype, device=device, requires_grad=True)
    ec = model.coulomb_graph(x0, pos, cell, pbc)
    g = torch.autograd.grad(ec, x0, create_graph=True)[0].reshape(-1)
    J = torch.vmap(lambda v: torch.autograd.grad(g, x0, v, retain_graph=True)[0].reshape(-1), chunk_size=32)(torch.eye(4 * n, dtype=pos.dtype, device=device)).detach()
    H = torch.diag(torch.cat([eta.view(n, 1), (1.0 / al).view(n, 1).expand(n, 3)], 1).reshape(-1)).detach()
    b = torch.cat([chi.view(n, 1), -ev], 1).reshape(-1).detach()
    A = J + H; m = 4 * n
    Cc = torch.zeros(2, m, dtype=pos.dtype, device=device)
    ic = torch.as_tensor(np.where(iscat)[0], device=device); ia = torch.as_tensor(np.where(~iscat)[0], device=device)
    Cc[0, 4 * ic] = 1.0; Cc[1, 4 * ia] = 1.0
    K = torch.zeros(m + 2, m + 2, dtype=pos.dtype, device=device); K[:m, :m] = A; K[:m, m:] = -Cc.T; K[m:, :m] = Cc
    solve = lambda d: torch.linalg.solve(K, torch.cat([-b, d]))[:m]
    xa = solve(torch.tensor([0.0, 0.0], dtype=pos.dtype, device=device))
    x1 = solve(torch.tensor([1.0, -1.0], dtype=pos.dtype, device=device)) - xa
    x0v = xa
    inv_es, inv_site = float(x1 @ J @ x1), float(x1 @ H @ x1)
    dmu_s = -float((b + A @ x0v) @ x1)
    Qstar = dmu_s / (inv_es + inv_site)
    Qfree = float(model(bd, compute_force=False)["density_coefficients"][:, 0][ic].sum().detach())
    return dict(inv_es=inv_es, inv_site=inv_site, dmu_s=dmu_s, Qstar=Qstar, Qfree=Qfree)


res = {}
for sp in STATES:
    model.load_state_dict(torch.load(sp, map_location=device)); model.eval()
    res[sp] = {}
    for comp in EV.CAT:
        rows = []
        for i, D in enumerate([6, 8, 10, 12, 15, 18, 20, 25, 30]):
            st = read(f"{EV.RAW}/X2_physics_probe/{comp}/D{D:+06.2f}/POSCAR")
            iscat = np.array([x in EV.CAT[comp] for x in st.get_chemical_symbols()])
            A2 = float(np.linalg.norm(np.cross(st.cell[0], st.cell[1])))
            c = st.cell.lengths()[2]; zz = st.positions[:, 2] % c
            zc, za = EV.cm(zz[iscat], c), EV.cm(zz[~iscat], c); rel = lambda v, z0: (v - z0 + c / 2) % c - c / 2
            gap = float(((za + rel(zz[~iscat], za).min()) - (zc + rel(zz[iscat], zc).max())) % c)
            r = audit(st, iscat)
            k = 2 * EV.EPS0 * A2
            inv_dft = (gap - EV.DIND[comp][D]) / k
            r.update(D=D, g=gap, A=A2, delta_es=gap - k * r["inv_es"], delta_tot=gap - k * (r["inv_es"] + r["inv_site"]),
                     site_frac=r["inv_site"] / (r["inv_es"] + r["inv_site"]), inv_dft=inv_dft, delta_dft=EV.DIND[comp][D],
                     dmu_dft=EV.DMU[comp], Q_dft=EV.QIND[comp][D],
                     dft_identity_dmu=EV.QIND[comp][D] * inv_dft)
            rows.append(r)
        res[sp][comp] = rows
        print(f"== {sp} {comp}: D | Q*/Qfree-1 | dmu_s (DFT {EV.DMU[comp]}) | 1/C_es 1/C_site (site %) | 1/C_DFT | delta_es delta_tot (DFT)")
        for r in rows:
            print(f"  {r['D']:2d} | {r['Qstar'] / r['Qfree'] - 1:+.1e} | {r['dmu_s']:.3f} | {r['inv_es']:.3f} {r['inv_site']:.3f} ({100 * r['site_frac']:.1f} %) | "
                  f"{r['inv_dft']:.3f} | {r['delta_es']:.2f} {r['delta_tot']:.2f} ({r['delta_dft']}) | DFT identity dmu {r['dft_identity_dmu']:.3f}", flush=True)
json.dump(res, open(OUT, "w"), indent=1)
