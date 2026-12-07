"""B2 evaluation of a trained X17 state: W_model(q) = phi_vac - mu vs DFT W_label(q) = E_F - V_LOCPOT(z_vac) for every
charged isolated layer in b2_labels.json (trained and held-out q), plus dW/dq per layer. Same phi convention as x17_step3.py.
Usage: python x17_wq_eval.py state.pt b2_labels.json out.json"""
import json, math, os, sys
import numpy as np
import torch
from ase.io import read
from x17_common import build
import x17_eval as EV
from mace.tools import torch_geometric

ST, B2J, OUT = sys.argv[1:4]
args, device, model, _, _ = build(order=2)
model.load_state_dict(torch.load(ST, map_location=device)); model.eval()


def phi_at(posz, q, dz, c, A_, zev, nz=4000, sig=1.5):
    z = np.arange(nz) * c / nz; n = np.zeros(nz)
    for k in (-1, 0, 1):
        u = z[None, :] - posz[:, None] - k * c
        g = np.exp(-0.5 * (u / sig) ** 2) / (math.sqrt(2 * math.pi) * sig)
        n += (q[:, None] * g + dz[:, None] * (u / sig ** 2) * g).sum(0)
    n /= A_
    G = 2 * np.pi * np.fft.fftfreq(nz, d=c / nz); nk = np.fft.fft(n); ph = np.zeros_like(nk)
    ph[1:] = nk[1:] / G[1:] ** 2 / EV.EPS0
    return float(np.interp(zev, z, np.real(np.fft.ifft(ph)), period=c))


lab = json.load(open(B2J))["labels"]; b2dir = os.path.dirname(os.path.abspath(B2J)); rows = []
for t, r in sorted(lab.items()):
    src = os.path.join(b2dir, t) if r["q"] != 0 else os.path.join(b2dir, "..", "X4_validation", r["comp"], f"{r['D']}_{r['layer']}")
    at = read(os.path.join(src, "POSCAR"))
    at.info.update(total_charge=float(r["q"]), fermi_level=0.0, external_field=np.zeros(3)); at.arrays["molID"] = np.zeros(len(at), dtype=int)
    d = EV.mace_scf.data.ExtAtomicData.from_config(EV.mace.data.config_from_atoms(at, key_specification=EV.KS), z_table=EV._zt(model),
                                                     cutoff=float(model.m.r_max), atomic_multipoles_max_l=1, heads=["Default"])
    bd = next(iter(torch_geometric.dataloader.DataLoader(dataset=[d], batch_size=1, shuffle=False))).to(device).to_dict()
    out = model(bd, compute_force=False)
    x = out["density_coefficients"].detach().cpu().numpy(); c = float(at.cell.lengths()[2])
    A_ = float(np.linalg.norm(np.cross(at.cell[0], at.cell[1]))); zc = EV.cm(at.positions[:, 2] % c, c)
    W = phi_at(at.positions[:, 2] % c, x[:, 0], x[:, 2], c, A_, (zc + c / 2) % c) - float(out["fermi_level"].detach())
    rows.append(dict(tag=t, comp=r["comp"], layer=r["layer"], D=r["D"], q=r["q"], W_model=W, W_dft=r["W_label"], res=W - r["W_label"]))
    print(f"{t:36s} W model {W:+8.3f}  DFT {r['W_label']:+8.3f}  res {1000 * (W - r['W_label']):+7.0f} meV", flush=True)
json.dump(rows, open(OUT, "w"), indent=1)
