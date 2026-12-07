"""X15 Part A: SCF diagnosis and M1b knob sweep on FIXED model snapshots (no optimisation). Run in x15_train/r1b.

Model build = fit_test_r1b2.py (run_train path; statistics from the full train loader), then load_state_dict(snapshot).
Batch = the fit-test batch (8 labelled stacks + 16 isolated layers, 24 graphs).

mode "diag" <kind> <ckpt...>: for each snapshot
  * M1 (M1b with no overrides == M1) at the training cap 50 / tol 1e-6: status, steps, per-graph residual history;
  * the wrapper path (linearize_solve, forces on, training=True): post-solve density residual and fallback;
  * reference solve: M1b, max_steps 2000, tol 1e-12, per graph;
  * fixed-mu Jacobian J = dF/dp of each graph at the reference solution (dense, single-graph batch):
    max |lambda|, max Re lambda, min Re lambda  (Re lambda >= 1 => non-contractive for any damped mixing).
mode "sweep" <kind> <settings.json> <ckpt...>: for each knob setting (dict of M1b overrides) and snapshot:
  Anderson status/steps/final residual per graph, post-solve residual, fallback. Judged by SCF metrics only.
mode "qscan" <kind> <ckpt...>: existence test of the constant-charge fixed point. For each mu on a grid (same mu for
  all graphs) the FIXED-mu problem p = F(p, mu) is solved by damped iteration (beta 0.3, 400 its; the fixed-mu map
  is contractive on these snapshots, |lambda| <= 0.4); records Q*_g(mu) = total charge of the solution and its residual.
  A constant-charge solution exists for graph g iff Q*_g(mu) - Q0_g changes sign on the grid (or hits 0).
Usage: python scf_diag.py diag mlp out.json ck1.pt ck2.pt ...
       python scf_diag.py sweep mlp settings.json out.json ck1.pt ...
"""
import json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, "/path/to/repo/mlip/training/x15_tests")
sys.path.insert(0, HERE)
import numpy as np
import torch
import x15_patches as P
import x15_r1_m2 as M

M.apply_all_r1(os.path.join(HERE, "m2_labels.json"), 2026101902)
import x15_m1b as M1B
M1B.apply_m1b()
import mace.data
from mace import tools
from mace.tools import torch_geometric
import mace_scf.utils as msu
import mace_scf.utils.run_train_utils as RTU
from mace_scf.utils.check_args import check_config_conflicts
from mace_scf.utils.load_data import load_train_valid_sets_from_xyz
from mace_scf.utils.model_training_wrappers import FixedPointWrapper
from mace_scf.electrostatics.fixed_point_options import validate_fixed_point_scf_options, FIXED_POINT_SCF_DEFAULTS

MODE, KIND = sys.argv[1], sys.argv[2]
MU_GRID = [float(x) for x in np.arange(-float(os.environ.get("X15_MU_MAX", "6")), float(os.environ.get("X15_MU_MAX", "6")) + 0.01, float(os.environ.get("X15_MU_STEP", "0.25")))]
QSCAN_ITS = int(os.environ.get("X15_QSCAN_ITS", "400"))
if MODE == "sweep":
    SETTINGS = json.load(open(sys.argv[3])); OUT = sys.argv[4]; CKPTS = sys.argv[5:]
else:
    OUT = sys.argv[3]; CKPTS = sys.argv[4:]

REC = {"fb": 0, "post": None}
_orig_unroll = FixedPointWrapper._forward_unroll_scf
_orig_post = FixedPointWrapper._linearize_post_solve_residuals


def _count(self, *a, **k):
    REC["fb"] += 1
    return _orig_unroll(self, *a, **k)


def _post(self, *a, **k):
    r = _orig_post(self, *a, **k)
    REC["post"] = float(r[0])
    return r


FixedPointWrapper._forward_unroll_scf = _count
FixedPointWrapper._linearize_post_solve_residuals = _post

CFG = json.load(open(os.path.join(HERE, "r1_config.json")))
argv = list(CFG["argv"])
import x15_charge_update as XCU                     # registers OneBodyChargeStateUpdate (variant (c))
if XCU.UPDATE_CONFIGS[KIND] is not None:
    argv += ["--fixedpoint_update_config", repr(XCU.UPDATE_CONFIGS[KIND])]
args = msu.extended_arg_parser().parse_args(argv)
check_config_conflicts(args)
tools.set_seeds(args.seed)
device = tools.init_device(args.device)
tools.set_default_dtype(args.default_dtype)
args.key_specification = mace.data.KeySpecification()
hd = next(iter(args.heads.values()))
args.key_specification.update(info_keys=hd.get("info_keys", {}), arrays_keys=hd.get("arrays_keys", {}))
train_set, _, z_table, atomic_energies, _ = load_train_valid_sets_from_xyz(args, args.config_type_weights)
train_loader = torch_geometric.dataloader.DataLoader(dataset=train_set, batch_size=args.batch_size, shuffle=True, drop_last=True)
if args.compute_avg_num_neighbors:
    import mace.modules
    args.avg_num_neighbors = mace.modules.compute_avg_num_neighbors(train_loader)
atomic_charges = RTU.get_formal_charges(args.model, args.formal_charges_from_data, args.atomic_formal_charges, z_table)
args.fermi_level_offset = RTU.get_fermi_level_offset(train_loader, args, device)
args.field_feature_norms = RTU.get_field_feature_norms(train_loader, args, device, fermi_level_offset=args.fermi_level_offset)
args.atom_density_scaling = RTU.get_atom_density_scaling(train_loader, args, device, z_table=z_table)
model = RTU.build_model(args=args, z_table=z_table, atomic_energies=atomic_energies, atomic_charges=atomic_charges,
                        train_loader=train_loader).to(device)
fit = [d for d in train_set if int(round(float(d.m2_role))) in (1, 2, 3)]
assert len(fit) == 24
batch = next(iter(torch_geometric.dataloader.DataLoader(dataset=fit, batch_size=24, shuffle=False))).to(device)
BD = batch.to_dict()
fpo = args.train_schedule[0]["fixed_point_training_options"]
wrapper = msu.make_model_wrapper(model=model, optimizer=None, output_args={"energy": True, "forces": True, "virials": False,
                                 "stress": False, "polarizability": False}, fixed_point_training_options=fpo)
NAMES = []
for g in range(24):
    r = int(round(float(batch.m2_role[g]))); grp = int(round(float(batch.m2_group[g])))
    stack = next(n for n, v in M.LABELS.items() if v["group"] == grp and v["role"] == 1)
    NAMES.append(stack.split("/", 1)[1] + ["", "", "|iso_cat", "|iso_an"][r])


def anderson(cfg_over, max_steps=None, tol=1e-6):
    M1B.apply_m1b(**cfg_over, **({"max_steps": max_steps} if max_steps else {}))
    with torch.enable_grad():
        ls = model.local_part(BD)
        opts = validate_fixed_point_scf_options({"num_scf_steps": 50, "scf_tolerance": tol, "mixing_parameter": 0.1,
                                                 "constant_charge": True}, FIXED_POINT_SCF_DEFAULTS)
        t = time.time()
        r = M1B.converge_constant_charge_m1b(model, BD, ls, ls.field_independent_charge_density.detach().clone(),
                                             BD["fermi_level"].clone(), opts)
        dt = time.time() - t
    li = M1B.converge_constant_charge_m1b.last_info
    H = np.array(li["res_hist"])                                  # [iters, graphs]
    return r, li, H, ls, dt


def per_graph_final(H, tol):
    """per graph: final residual, first iteration below tol (or None)"""
    out = []
    for g in range(H.shape[1]):
        below = np.where(H[:, g] < tol)[0]
        out.append(dict(final=float(H[-1, g]), first_below=int(below[0]) + 1 if len(below) else None,
                        min=float(H[:, g].min()), argmin=int(H[:, g].argmin()) + 1))
    return out


def wrapper_check(cfg_over, max_steps=None):
    M1B.apply_m1b(**cfg_over, **({"max_steps": max_steps} if max_steps else {}))
    REC["post"] = None; fb0 = REC["fb"]
    out = wrapper(model, dict(BD), training=True)
    li = M1B.converge_constant_charge_m1b.last_info
    for p in model.parameters():
        p.grad = None
    return dict(status=li["status"], steps=li["steps"], restarts=li["restarts"], final_res_max=float(li["residual"].max()),
                post_res=REC["post"], fallback=REC["fb"] > fb0)


def jacobian_stats(ref_density, ref_mu):
    """per graph: spectrum of J = dF/dp at fixed mu, and of the constant-charge operator J_eff = (I - g e^T/(e^T g)) J
    (g = dF/dmu, e = charge components), which is what the Fukui projection + mu update iterate; composition of the
    top J_eff eigenvector (charge vs z-dipole share, per species)."""
    res = []
    for g_ in range(24):
        gb = next(iter(torch_geometric.dataloader.DataLoader(dataset=[fit[g_]], batch_size=1, shuffle=False))).to(device).to_dict()
        sl = slice(int(BD["ptr"][g_]), int(BD["ptr"][g_ + 1]))
        dens = ref_density[sl].detach(); mu0 = ref_mu[g_:g_ + 1].detach()
        with torch.enable_grad():
            ls = model.local_part(gb)
            q0 = ls.field_independent_charge_density.detach()

            def F(pflat, mu):
                p = pflat.reshape(dens.shape)
                ff = model.features_from_fermi_level(gb["batch"], ls.positions, mu)
                fd, _ = model.scf_step(gb, ls, p, p, ff)
                return (q0 + fd).reshape(-1)
            J = torch.autograd.functional.jacobian(lambda x: F(x, mu0), dens.reshape(-1).clone()).detach()
            gvec = torch.autograd.functional.jacobian(lambda m: F(dens.reshape(-1), m), mu0.clone()).detach().reshape(-1)
        n = dens.numel(); e = torch.zeros(n, dtype=J.dtype, device=J.device); e[0::4] = 1.0
        Pm = torch.eye(n, dtype=J.dtype, device=J.device) - torch.outer(gvec, e) / (e @ gvec)
        Je = Pm @ J
        ev = torch.linalg.eigvals(J).cpu().numpy()
        eve, V = torch.linalg.eig(Je)
        eve = eve.cpu().numpy(); k = int(np.argmax(eve.real)); v = np.abs(V[:, k].cpu().numpy()) ** 2
        v = v.reshape(-1, 4); syms = [str(z) for z in fit[g_].node_attrs.argmax(-1).tolist()]
        comp = dict(q_share=float(v[:, 0].sum() / v.sum()), dz_share=float(v[:, 2].sum() / v.sum()),
                    dxy_share=float((v[:, 1] + v[:, 3]).sum() / v.sum()))
        res.append(dict(name=NAMES[g_], max_abs=float(np.abs(ev).max()), max_re=float(ev.real.max()), min_re=float(ev.real.min()),
                        eff_max_re=float(eve.real.max()), eff_max_abs=float(np.abs(eve).max()), eff_min_re=float(eve.real.min()),
                        top_mode=comp, top_mode_atom_weight=v.sum(1).round(3).tolist(), node_species_index=syms,
                        sum_g=float(e @ gvec)))
    return res


results = []
for ck in CKPTS:
    model.load_state_dict(torch.load(ck, map_location=device))
    entry = dict(ckpt=os.path.basename(ck))
    if MODE == "qscan":
        with torch.no_grad():
            ls = model.local_part(BD)
        Qs, Rs = [], []
        for mu in MU_GRID:
            muv = torch.full_like(BD["fermi_level"], mu)
            with torch.enable_grad():
                ff = model.features_from_fermi_level(BD["batch"], ls.positions, muv)
            p = ls.field_independent_charge_density.detach().clone()
            with torch.no_grad():
                for it in range(QSCAN_ITS):
                    fd, _ = model.scf_step(BD, ls, p, p, ff.detach())
                    new = ls.field_independent_charge_density + fd
                    f = new - p
                    p = p + 0.3 * f
                res = P._per_graph_mean(f, BD["batch"], 24)
                from mace.tools.scatter import scatter_sum as _ss
                Q = _ss(p[:, 0], BD["batch"], dim=-1, dim_size=24) - BD["total_charge"]
            Qs.append(Q.cpu().numpy()); Rs.append(res.cpu().numpy())
        Qs, Rs = np.array(Qs), np.array(Rs)                  # [n_mu, 24]
        entry["mu_grid"] = MU_GRID; entry["Q_minus_Q0"] = Qs.tolist(); entry["fixed_mu_residual"] = Rs.tolist()
        entry["graphs"] = []
        for g in range(24):
            q = Qs[:, g]; root = bool(np.any(np.sign(q[:-1]) != np.sign(q[1:])) or np.any(q == 0))
            mono = "decreasing" if np.all(np.diff(q) <= 1e-12) else ("increasing" if np.all(np.diff(q) >= -1e-12) else "non-monotonic")
            entry["graphs"].append(dict(name=NAMES[g], root_exists=root, Qrange=[float(q.min()), float(q.max())], shape=mono,
                                        max_fixed_mu_residual=float(Rs[:, g].max())))
        nroot = sum(x["root_exists"] for x in entry["graphs"])
        print(f"{entry['ckpt']}: graphs with a constant-charge root on the mu grid: {nroot}/24; max fixed-mu residual {Rs.max():.1e}", flush=True)
        for x in entry["graphs"]:
            if not x["root_exists"] or x["shape"] == "non-monotonic":
                print(f"   {x['name']:34s} root {x['root_exists']}  Q-Q0 range [{x['Qrange'][0]:+.4f}, {x['Qrange'][1]:+.4f}]  {x['shape']}", flush=True)
    elif MODE == "diag":
        r50, li50, H50, _, dt50 = anderson({})
        entry["M1_cap50"] = dict(status=li50["status"], steps=li50["steps"], restarts=li50["restarts"], time_s=dt50,
                                 per_graph=per_graph_final(H50, 1e-6), res_hist=H50.tolist())
        entry["wrapper_M1"] = wrapper_check({})
        rr, lir, Hr, _, dtr = anderson({"safe_solve": True}, max_steps=2000, tol=1e-12)
        entry["reference"] = dict(status=lir["status"], steps=lir["steps"], restarts=lir["restarts"], time_s=dtr,
                                  per_graph=per_graph_final(Hr, 1e-6), final_max=float(Hr[-1].max()))
        entry["jacobian"] = jacobian_stats(rr.density, rr.fermi_level)
        bad = [k for k, x in enumerate(entry["M1_cap50"]["per_graph"]) if x["first_below"] is None]
        print(f"{entry['ckpt']}: M1 cap50 {li50['status']} steps {li50['steps']} restarts {li50['restarts']} | not converged graphs "
              f"{[NAMES[k] for k in bad]} | wrapper post_res {entry['wrapper_M1']['post_res']} fb {entry['wrapper_M1']['fallback']} | "
              f"ref {lir['status']} steps {lir['steps']} final {entry['reference']['final_max']:.1e} | "
              f"J maxRe {max(j['max_re'] for j in entry['jacobian']):.3f} | J_eff maxRe {max(j['eff_max_re'] for j in entry['jacobian']):.3f} "
              f"minRe {min(j['eff_min_re'] for j in entry['jacobian']):.2f}", flush=True)
        for j in entry["jacobian"]:
            print(f"   J {j['name']:32s} maxRe {j['max_re']:.3f} | eff maxRe {j['eff_max_re']:.3f} minRe {j['eff_min_re']:.2f} | top mode q {j['top_mode']['q_share']:.2f} "
                  f"dz {j['top_mode']['dz_share']:.2f} dxy {j['top_mode']['dxy_share']:.2f}", flush=True)
        for k in bad:
            h = H50[:, k]
            print(f"   {NAMES[k]:32s} res every 5 it: " + " ".join(f"{x:.1e}" for x in h[::5]) +
                  f" | ref first<1e-6 at {entry['reference']['per_graph'][k]['first_below']} | J max|l| {entry['jacobian'][k]['max_abs']:.3f} "
                  f"maxRe {entry['jacobian'][k]['max_re']:.3f} minRe {entry['jacobian'][k]['min_re']:.2f}", flush=True)
    else:
        entry["settings"] = []
        for name, s in SETTINGS.items():
            over = dict(s); cap = over.pop("max_steps", None)
            try:
                _, li, H, _, dt = anderson(over, max_steps=cap)
            except Exception as exc:          # e.g. M1's singular Anderson LSQ (no safe_solve) -> record as a crash
                row = dict(name=name, over=s, status="CRASH", error=repr(exc)[:200])
                entry["settings"].append(row)
                print(f"{entry['ckpt']:36s} {name:22s} CRASH {repr(exc)[:120]}", flush=True)
                continue
            pg = per_graph_final(H, 1e-6)
            try:
                w = wrapper_check(over, max_steps=cap)
            except Exception as exc:
                w = dict(status="CRASH", steps=-1, post_res=None, fallback=None, error=repr(exc)[:200])
            row = dict(name=name, over=s, status=li["status"], steps=li["steps"], restarts=li["restarts"], time_s=dt,
                       graphs_converged=sum(x["first_below"] is not None for x in pg), final_res_max=float(H[-1].max()),
                       wrapper=w)
            entry["settings"].append(row)
            print(f"{entry['ckpt']:36s} {name:22s} {li['status']:18s} steps {li['steps']:4d} graphs<1e-6 {row['graphs_converged']:2d}/24 "
                  f"final {row['final_res_max']:.1e} t {dt:5.1f}s | wrapper {w['status']} steps {w['steps']} post {w['post_res']} fb {w['fallback']}",
                  flush=True)
    results.append(entry)
    json.dump(results, open(OUT, "w"), default=str)
print("done")
