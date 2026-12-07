"""C2 port checks (protocol §D): (p2) label wiring - 4 labelled stacks with exactly one Al and one Pt partner each,
layer_charge_ref = [Q, -Q] from m2_labels_c2.json; (p3) W convention - the trainer's phi_at (B2 loss) and the
evaluator's x17_eval.phi_vac give the same W on the D10-cell charged slabs for one (untrained) model."""
import json, math, os
import numpy as np, torch
from ase import Atoms
from x17_common import build
import x15_r1_m2 as M
import x17_eval as EV, x17c2_eval as EV2
D = os.environ["X17C2_DIR"]
args, device, model, train_set, valid_set = build(seed=2026101902, order=2, r_max=7.5)
lab = json.load(open(f"{D}/m2_labels_c2.json"))["stacks"]
role = [int(round(float(d.m2_role))) for d in train_set]; grp = [int(round(float(d.m2_group))) for d in train_set]
ok = True
for i in [i for i, r in enumerate(role) if r == 1]:
    nm = M.GROUP_NAME(grp[i]); part = sorted(role[j] for j in range(len(role)) if grp[j] == grp[i])
    Qref = train_set[i].layer_charge_ref.view(-1).tolist(); Qlab = lab[nm]["Q_ind"]
    good = part == [1, 2, 3] and abs(Qref[0] - Qlab) < 1e-12 and abs(Qref[1] + Qlab) < 1e-12
    ok &= good; print(f"(p2) {nm}: roles {part}  Qref {Qref}  label {Qlab:.4f}  {'OK' if good else 'FAIL'}")
print("(p2) labelled stacks:", role.count(1), "partners:", role.count(2), role.count(3), "->", "PASS" if ok and role.count(1) == 4 else "FAIL")
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "x17c2_step3.py")).read()
exec(src[src.index("def phi_at("):src.index("B2 = []")], globals())         # the trainer's phi_at, verbatim
mx = 0.0
for r in json.load(open(f"{D}/b2_labels_c2.json"))["labels"]:
    a = Atoms(r["symbols"], positions=r["positions"], cell=r["cell"], pbc=True); o = EV2.run_q(model, device, a, r["q"])
    c = float(a.cell.lengths()[2]); A_ = float(np.linalg.norm(np.cross(a.cell[0], a.cell[1]))); zv = (EV.cm(a.positions[:, 2] % c, c) + c / 2) % c
    t = lambda x: torch.tensor(x, dtype=torch.float64)
    w1 = float(phi_at(t(a.positions[:, 2] % c), t(o["q"]), t(o["dz"]), c, A_, t(zv))) - o["mu"]
    w2 = EV.phi_vac(a, o["q"], o["dz"]) - o["mu"]
    mx = max(mx, abs(w1 - w2)); print(f"(p3) {r['el']} q {r['q']:+.2f}: trainer {w1:.5f}  evaluator {w2:.5f}  diff {1000 * (w1 - w2):+.2f} meV")
print("(p3)", "PASS" if mx < 2e-3 else "FAIL", f"(max |diff| {1000 * mx:.2f} meV; threshold 2)")
