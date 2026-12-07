"""Audit check: in a second-order (linear-response) variational model with local parameters, the induced multipole
pattern per unit transferred charge, (x_stack - x_iso)/Q, should be D-independent once the layers are beyond the
cutoff. Load the trained X17 fit model (fit1500_state.pt) and compare the normalized induced pattern across D.
Also report the same for the X15 R1-allD model is NOT done here (different code path)."""
import numpy as np, torch
from x17_common import build
import mace.data, mace_scf.data
from mace.tools import AtomicNumberTable, torch_geometric
from ase.io import read

args, device, model, train_set, _ = build()
model.load_state_dict(torch.load("fit1500_state.pt", map_location=device))
model.eval()
RAW = "/path/to/repo/mlip/training/x15_train/r1/raw"
CAT = {"LaFeAsO": ("La", "O"), "CaFeAsF": ("Ca", "F")}
ZT = AtomicNumberTable([int(z) for z in model.m.atomic_numbers])
KS = mace.data.KeySpecification()
KS.update(info_keys={"total_charge": "total_charge", "fermi_level": "fermi_level", "external_field": "external_field"}, arrays_keys={"molID": "molID"})


def run(a):
    a = a.copy(); a.info.update(total_charge=0.0, fermi_level=0.0, external_field=np.zeros(3))
    a.arrays["molID"] = np.array([0 if s in ("La", "Ca", "O", "F") else 1 for s in a.get_chemical_symbols()])
    d = mace_scf.data.ExtAtomicData.from_config(mace.data.config_from_atoms(a, key_specification=KS), z_table=ZT,
                                                 cutoff=float(model.m.r_max), atomic_multipoles_max_l=1, heads=["Default"])
    bd = next(iter(torch_geometric.dataloader.DataLoader(dataset=[d], batch_size=1, shuffle=False))).to(device).to_dict()
    return model(bd, compute_force=False)["density_coefficients"].detach().cpu().numpy()


for comp in CAT:
    pats = {}
    for D in [6, 8, 10, 12, 15, 18, 20, 25, 30]:
        st = read(f"{RAW}/X2_physics_probe/{comp}/D{D:+06.2f}/POSCAR")
        iscat = np.array([x in CAT[comp] for x in st.get_chemical_symbols()]); ic, ia = np.where(iscat)[0], np.where(~iscat)[0]
        xs, xc, xa = run(st), run(st[list(ic)]), run(st[list(ia)])
        dx = xs.copy(); dx[ic] -= xc; dx[ia] -= xa
        Q = dx[ic, 0].sum()
        pats[D] = (dx[:, [0, 2]] / Q, Q)          # monopole and z-dipole per unit Q
    ref = pats[30][0]
    print(f"== {comp}: max |pattern(D) - pattern(D30)| per unit Q (monopole, z-dipole), and Q")
    for D, (p, Q) in pats.items():
        d = np.abs(p - ref).max(axis=0)
        print(f"   D{D:2d}  Q {Q:.4f}  dq/Q {d[0]:.4f}  dpz/Q {d[1]:.4f} (e.A per e)")
