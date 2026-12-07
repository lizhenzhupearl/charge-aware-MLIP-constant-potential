"""X15 launcher monkeypatches for MACE-SCF (commit 2955ca0). No mace-scf source file is edited.

Approved protocol: mlip/protocols/X15_macescf_protocol.md, §3 and §8.

Usage (in a launcher, BEFORE any FixedPointSCFRunner / FixedPointWrapper / WeightedLoss is built):

    import x15_patches
    x15_patches.apply_all()            # or apply_m1(), apply_m2_m3(), apply_data_patch()

M1  Anderson (Pulay) mixing inside the constant-charge SCF loop
    -> replaces `fixed_point_scf.converge_constant_charge` and the name bound in
       `fixed_point_runner` (FixedPointSCFRunner looks it up at construction time).
    Keeps, unchanged from the original loop:
       * the Fukui-function total-charge projection p[:,0] += f_i * (Q0 - Q), f_i = (dq_i/dmu) / sum_j dq_j/dmu,
         with dq/dmu from autograd through the node-wise Fermi features (same calls as the original);
       * the Newton Fermi-level update FORMULA mu += clamp((Q0 - Q)/sum dq/dmu, -1, 1), including the
         original's small-gradient branch (|sum dq/dmu| < 1e-6 -> step -sign(dQ)).
    Replaces the linear mixing  p <- p + beta (F(p) - p)  by Anderson type-II mixing
       p_{k+1} = p_k + beta f_k - (dX + beta dF) gamma,   gamma = argmin ||f_k - dF gamma||_2 (+1e-12 ridge)
    with f_k = F(p_k, mu_k) - p_k, history m (default 8), beta (default 0.1), computed PER GRAPH.
    DEVIATIONS (both found necessary in T1, see t1.log; the literal versions remain selectable):
     (a) Q in the Newton numerator = total charge of the map output F(p_k, mu_k)  (M1_CONFIG
         mu_charge="output"; this is the original formula with beta = 1). The literal port
         (mu_charge="anderson": charge of the Anderson-extrapolated density) stalls mu because the
         extrapolation cancels the charge component -- the X14-F2 numpy loop had this flaw and its
         "converged" states had residuals up to 3e-2 and mu off by ~3x. mu_charge="plain_mix"
         (charge of p + beta f, exactly the original's quantity) is correct but needs 120-190 steps.
     (b) Safeguard: if ||f_k|| > 10 x (best ||f|| since the last restart) for a graph, AND the graph
         has had >= restart_grace (default 8 = m) Anderson steps since its last (re)start, that graph's
         history is cleared and a plain mixing step p + beta f is taken. With restart_grace = 0 (the
         literal spec) the safeguard fires on the normal transient growth of the first Anderson steps
         on stiff (metallic) maps and the plain step, unstable when beta*|lambda_min| > 2, then diverges.
    Convergence: mean|f| per graph < scf_tolerance AND |Q - Q0| < 1e-3 (the original's charge tol).
    NOTE: the original tests mean|p_{k+1} - p_k| (= beta*mean|f| for linear mixing); M1 tests the
    residual itself, which is stricter. Divergence: non-finite, |Q| of the Anderson density > 10
    (original constant), or mean|f| > 1e8.  scf_options.mixing_parameter is IGNORED by M1; beta/m come
    from M1_CONFIG.
    The compiled evaluator (`compiled_fixed_point.py`, used by the ASE calculator in compiled mode)
    has its own loop and is NOT patched.

M2  Partition-free layer losses (registered in `loss._LOSS_FUNCTIONS`), layers from per-atom molID
    (cation layer = 0, anion layer = 1; data path molID -> ExtAtomicData.cluster_batch):
    "layer_charge":  per config  sum_l (Q_l - Qref_l)^2,  Q_l = sum_{i in l} q_i   (units e^2)
    "layer_moment":  per config  sum_l sum_{h in lower,upper} (M_lh - Mref_lh)^2   (units (e A)^2)
         M_lh = sum_{i in l} w_ih (q_i dz_i + d_z,i),
         dz_i = minimum-image z offset of atom i from its layer centre (mean of min-image z of the
                layer's atoms, anchored at the layer's first atom); requires c || z and a,b in xy;
         w_i,upper = 1 if dz_i > +HALF_TOL, 0 if dz_i < -HALF_TOL, 1/2 otherwise (atoms in the
                midplane, e.g. O / Fe planes, are split evenly); w_i,lower = 1 - w_i,upper;
         d_z,i = density_coefficients[i, 2]  (e3nn l=1 order (y,z,x), as in compute_total_charge_dipole).
       The reference is a MOMENT (e A), i.e. Q_half * delta for a planar-integral delta; the label
       uses the FULL model multipoles (not "induced" ones), so references must be total half-layer
       moments (see report).
    Per-config references come from atoms.info["layer_charge_ref"] (length L) and
    atoms.info["layer_moment_ref"] (length 2L, ordered [l0_lower, l0_upper, l1_lower, l1_upper, ...]),
    read through the head's info_keys and attached to ExtAtomicData by `apply_data_patch()`.
    Configs without both references get weight 0 (layer_ref_weight). Loss = mean over graphs of
    ref.weight * layer_ref_weight * per-config value (same reduction style as mace-scf's losses).

M3  "layer_separation" regulariser: per config sum_l Var_{i in l}(q_ind,i)  (population variance),
    q_ind = density_coefficients[:,0] - field_independent_charge_density[:,0] (induced charge);
    Var(q - mean_l q) == Var(q). Applied to configs with molID present (cluster_loss_weight > 0;
    mace-scf sets it to 0 when the molID array is absent). lambda = the WeightedLoss weight.
"""
import logging

import numpy as np
import torch
from mace.tools.scatter import scatter_sum

import mace_scf.electrostatics.fixed_point_scf as FPS
import mace_scf.electrostatics.fixed_point_runner as FPR
import mace_scf.electrostatics.loss as LOSS
import mace_scf.data.new_atomic_data as NAD
from mace_scf.electrostatics.fixed_point_state import SCFState

ORIG_converge_constant_charge = FPS.converge_constant_charge
ORIG_from_config = NAD.ExtAtomicData.from_config

M1_CONFIG = {"history": 8, "beta": 0.1, "restart_factor": 10.0, "restart_grace": 8, "div_residual": 1e8,
             "ridge": 1e-12, "mu_charge": "output"}
M2_CONFIG = {"num_layers": 2, "half_tol": 0.3}

# ----------------------------------------------------------------------------- M1


def _per_graph_mean(x, batch, num_graphs):
    """mean over all entries of x[n, c] belonging to each graph"""
    s = scatter_sum(x.abs().mean(dim=-1), batch, dim=0, dim_size=num_graphs)
    n = scatter_sum(torch.ones_like(batch, dtype=x.dtype), batch, dim=0, dim_size=num_graphs)
    return s / n


def converge_constant_charge_anderson(model, data, local_state, initial_density, initial_fermi_level,
                                      scf_options, compute_force: bool = False):
    """Drop-in replacement for fixed_point_scf.converge_constant_charge (same signature/return)."""
    logger = logging.getLogger(__name__)
    cfg = M1_CONFIG
    m, beta = int(cfg["history"]), float(cfg["beta"])
    batch = data["batch"]
    num_graphs = data["ptr"].numel() - 1
    nsteps = scf_options.num_scf_steps
    tol = scf_options.scf_tolerance
    target = data["total_charge"]
    q0 = local_state.field_independent_charge_density

    p = initial_density.clone()
    mu = initial_fermi_level.clone()
    if not compute_force:
        p = p.detach()
        mu = mu.detach()

    def evaluate(p, mu):
        node_fermi = torch.index_select(mu, 0, batch)
        node_fermi.requires_grad_(True)
        ffeat = model.features_from_fermi_level_nodewise(batch, local_state.positions, node_fermi)
        fdep, field_feats = model.scf_step(data, local_state, charge_density_in=p, total_charges=p,
                                           fermi_level_features=ffeat)
        dq_dmu = torch.autograd.grad(fdep[:, 0].sum(), node_fermi, retain_graph=True,
                                     create_graph=compute_force)[0]
        return q0 + fdep, field_feats, dq_dmu

    def project(p, dq_dmu):
        tot = scatter_sum(dq_dmu, batch, dim=-1, dim_size=num_graphs)
        fuk = dq_dmu / torch.index_select(tot, 0, batch)
        Q = scatter_sum(p[:, 0], batch, dim=-1, dim_size=num_graphs)
        deficit = torch.index_select(target - Q, 0, batch)
        p = p.clone()
        p[:, 0] = p[:, 0] + fuk * deficit
        return p, Q, tot

    # initial Fukui projection, exactly as the original (before the loop)
    _, _, dq_dmu = evaluate(p, mu)
    p, _, _ = project(p, dq_dmu)

    X, Fh = [], []                               # history of p_k and f_k (full tensors)
    hist_start = [0] * num_graphs                # per-graph restart index into X/Fh
    best = torch.full((num_graphs,), float("inf"), dtype=p.dtype, device=p.device)
    charges_history = [p.detach().clone()]
    status, terminated_step = "max_steps_reached", -1
    field_feats = None
    final_change = torch.full((num_graphs,), float("inf"), dtype=p.dtype, device=p.device)
    graph_masks = [batch == g for g in range(num_graphs)]
    n_restarts = 0

    for step_i in range(nsteps - 1):
        new, field_feats, dq_dmu = evaluate(p, mu)
        f = new - p
        res = _per_graph_mean(f.detach(), batch, num_graphs)
        final_change = res
        terminated_step = step_i
        Qp = scatter_sum(p[:, 0].detach(), batch, dim=-1, dim_size=num_graphs)
        if bool(torch.all(res < tol)) and bool(torch.all((Qp - target).abs() < FPS.CONSTANT_CHARGE_CONVERGED_TOTAL_CHARGE_TOL)):
            status = "converged"
            break
        if (not bool(torch.all(torch.isfinite(res)))) or bool(torch.any(res > cfg["div_residual"])):
            status = "diverged"
            break

        if not compute_force:
            f = f.detach()
        X.append(p); Fh.append(f)
        k = len(X) - 1
        p_new = p + beta * f
        corr = torch.zeros_like(p)
        for g in range(num_graphs):
            mask = graph_masks[g]
            fn = f[mask].detach().norm()
            if fn > cfg["restart_factor"] * best[g] and k - hist_start[g] >= cfg["restart_grace"]:
                hist_start[g] = k                 # safeguard: clear this graph's history
                n_restarts += 1
                best[g] = fn                      # restart the growth reference from here
            best[g] = torch.minimum(best[g], fn)
            lo = max(hist_start[g], k - m)
            if k - lo >= 1:
                dX = torch.stack([(X[j + 1] - X[j])[mask].reshape(-1) for j in range(lo, k)], dim=1)
                dF = torch.stack([(Fh[j + 1] - Fh[j])[mask].reshape(-1) for j in range(lo, k)], dim=1)
                A = dF.T @ dF
                A = A + cfg["ridge"] * torch.trace(A).clamp_min(1e-300) * torch.eye(A.shape[0], dtype=A.dtype, device=A.device)
                gam = torch.linalg.solve(A, dF.T @ f[mask].reshape(-1))
                c = ((dX + beta * dF) @ gam).reshape(f[mask].shape)
                corr = corr.index_put((mask.nonzero(as_tuple=True)[0],), c)
        p_new = p_new - corr

        # Fukui projection with the current dq/dmu, then Newton update of mu (formula as original)
        p_new, Q_mix, total_responses = project(p_new, dq_dmu)
        Q = Q_mix
        mode = cfg["mu_charge"]
        if mode == "output":          # charge of the map output F(p_k, mu_k)
            Q = scatter_sum(new[:, 0], batch, dim=-1, dim_size=num_graphs)
        elif mode == "plain_mix":     # charge of the plain linear-mixing candidate p + beta f (the original's Q)
            Q = scatter_sum((p + beta * f)[:, 0], batch, dim=-1, dim_size=num_graphs)
        elif mode != "anderson":      # "anderson": charge of the extrapolated density (literal port; stalls)
            raise ValueError(mode)
        if not compute_force:
            p_new = p_new.detach(); total_responses = total_responses.detach(); Q = Q.detach()
            field_feats = field_feats.detach()
        if bool(torch.any(Q_mix.detach().abs() > FPS.SCF_DIVERGED_TOTAL_CHARGE)):
            status = "diverged"
        small = total_responses.detach().abs() < 1e-6
        dQ = target - Q
        dQ = torch.where(small, torch.ones_like(dQ), dQ)
        dmu = dQ / total_responses
        dmu = torch.where(small, -torch.sign(dQ), dmu)
        mu = mu + dmu.clamp(-1.0, 1.0)
        if not compute_force:
            mu = mu.detach()
        p = p_new
        charges_history.append(p.detach().clone())
        if status == "diverged":
            break

    if len(charges_history) < 2:
        charges_history.append(p.detach().clone())
    logger.debug(f"anderson SCF {status} at step {terminated_step}, residual {final_change}, restarts {n_restarts}")
    converge_constant_charge_anderson.last_info = {"status": status, "steps": terminated_step + 1,
                                                   "residual": final_change.detach().clone(),
                                                   "restarts": n_restarts}
    return SCFState(density=p, fermi_level=mu, field_feats=field_feats,
                    charges_history=torch.stack(charges_history, dim=-1),
                    terminated_step=terminated_step, status=status, final_avg_abs_change=final_change)


converge_constant_charge_anderson.last_info = {}


def apply_m1():
    FPS.converge_constant_charge = converge_constant_charge_anderson
    FPR.converge_constant_charge = converge_constant_charge_anderson


def remove_m1():
    FPS.converge_constant_charge = ORIG_converge_constant_charge
    FPR.converge_constant_charge = ORIG_converge_constant_charge


# ----------------------------------------------------------------------------- data patch


def _from_config_with_layer_refs(cls, config, *args, **kwargs):
    """ExtAtomicData.from_config + per-config layer references (M2). Shapes: [1, L], [1, 2L], [] ."""
    d = ORIG_from_config.__func__(cls, config, *args, **kwargs)
    L = M2_CONFIG["num_layers"]
    qref = config.properties.get("layer_charge_ref")
    mref = config.properties.get("layer_moment_ref")
    have = qref is not None and mref is not None
    dt = torch.get_default_dtype()
    d.layer_charge_ref = torch.tensor(np.asarray(qref, float).reshape(1, L) if have else np.zeros((1, L)), dtype=dt)
    d.layer_moment_ref = torch.tensor(np.asarray(mref, float).reshape(1, 2 * L) if have else np.zeros((1, 2 * L)), dtype=dt)
    w = 1.0
    if have:
        w = float(config.property_weights.get("layer_charge_ref", 1.0))
    d.layer_ref_weight = torch.tensor(w if have else 0.0, dtype=dt)
    return d


def apply_data_patch():
    NAD.ExtAtomicData.from_config = classmethod(_from_config_with_layer_refs)


# ----------------------------------------------------------------------------- M2 / M3


def _layer_index(ref):
    """(graph, layer) flat index per atom; checks molIDs are 0..L-1."""
    L = M2_CONFIG["num_layers"]
    lid = ref["cluster_batch"].long()
    if lid.min() < 0 or lid.max() >= L:
        raise ValueError(f"molID must be in [0, {L - 1}], got range [{int(lid.min())}, {int(lid.max())}]")
    return ref["batch"] * L + lid, L


def layer_dz(ref):
    """minimum-image z offset of each atom from its (graph, layer) centre. Requires c || z."""
    L = M2_CONFIG["num_layers"]
    num_graphs = ref["ptr"].numel() - 1
    gl, _ = _layer_index(ref)
    cell = ref["cell"].view(-1, 3, 3)
    if torch.any(cell[:, 2, :2].abs() > 1e-8) or torch.any(cell[:, :2, 2].abs() > 1e-8):
        raise ValueError("layer losses require c parallel to z and a, b in the xy plane")
    cz = cell[:, 2, 2][ref["batch"]]
    z = ref["positions"][:, 2]
    # anchor: first atom of each (graph, layer)
    n_gl = num_graphs * L
    first = torch.full((n_gl,), -1, dtype=torch.long, device=z.device)
    idx = torch.arange(z.numel(), device=z.device)
    for k in range(n_gl):                       # small loop, n_gl = 2 * num_graphs
        sel = idx[gl == k]
        if sel.numel():
            first[k] = sel[0]
    anchor = z[first[gl]]
    dz = z - anchor
    dz = dz - cz * torch.round(dz / cz)
    cnt = scatter_sum(torch.ones_like(dz), gl, dim=0, dim_size=n_gl)
    centre = scatter_sum(dz, gl, dim=0, dim_size=n_gl) / cnt.clamp_min(1)
    return dz - centre[gl]


def layer_charges(ref, density):
    gl, L = _layer_index(ref)
    num_graphs = ref["ptr"].numel() - 1
    return scatter_sum(density[:, 0], gl, dim=0, dim_size=num_graphs * L).view(num_graphs, L)


def layer_half_moments(ref, density):
    """[n_graphs, 2L]: (lower, upper) half-layer moments sum w (q dz + d_z) for each layer."""
    gl, L = _layer_index(ref)
    num_graphs = ref["ptr"].numel() - 1
    dz = layer_dz(ref)
    tol = M2_CONFIG["half_tol"]
    w_up = torch.where(dz > tol, torch.ones_like(dz), torch.where(dz < -tol, torch.zeros_like(dz), 0.5 * torch.ones_like(dz)))
    w_lo = 1.0 - w_up
    mom = density[:, 0] * dz + density[:, 2]      # d_z = coefficient index 2 (e3nn (y,z,x))
    lo = scatter_sum(w_lo * mom, gl, dim=0, dim_size=num_graphs * L).view(num_graphs, L)
    up = scatter_sum(w_up * mom, gl, dim=0, dim_size=num_graphs * L).view(num_graphs, L)
    return torch.stack([lo, up], dim=-1).view(num_graphs, 2 * L)


def _check_molid(ref, w):
    if torch.any((w > 0) & (ref["cluster_loss_weight"].view(-1) <= 0)):
        raise ValueError("layer loss requested on a config without molID (cluster_batch would be all zeros)")


def weighted_mse_layer_charge(ref, pred):
    w = ref["weight"].view(-1) * ref["layer_ref_weight"].view(-1)
    _check_molid(ref, w)
    Q = layer_charges(ref, pred["density_coefficients"])
    per = torch.sum((Q - ref["layer_charge_ref"].view(Q.shape)) ** 2, dim=-1)
    return torch.mean(w * per)


def weighted_mse_layer_moment(ref, pred):
    w = ref["weight"].view(-1) * ref["layer_ref_weight"].view(-1)
    _check_molid(ref, w)
    M = layer_half_moments(ref, pred["density_coefficients"])
    per = torch.sum((M - ref["layer_moment_ref"].view(M.shape)) ** 2, dim=-1)
    return torch.mean(w * per)


def layer_separation_regulariser(ref, pred):
    gl, L = _layer_index(ref)
    num_graphs = ref["ptr"].numel() - 1
    q = pred["density_coefficients"][:, 0] - pred["field_independent_charge_density"][:, 0]
    n = scatter_sum(torch.ones_like(q), gl, dim=0, dim_size=num_graphs * L).clamp_min(1)
    mean = scatter_sum(q, gl, dim=0, dim_size=num_graphs * L) / n
    var = scatter_sum((q - mean[gl]) ** 2, gl, dim=0, dim_size=num_graphs * L) / n
    per = var.view(num_graphs, L).sum(-1)
    w = ref["weight"].view(-1) * (ref["cluster_loss_weight"].view(-1) > 0).to(q.dtype)
    return torch.mean(w * per)


def apply_m2_m3():
    LOSS._LOSS_FUNCTIONS["layer_charge"] = weighted_mse_layer_charge
    LOSS._LOSS_FUNCTIONS["layer_moment"] = weighted_mse_layer_moment
    LOSS._LOSS_FUNCTIONS["layer_separation"] = layer_separation_regulariser


def apply_all():
    apply_m1()
    apply_data_patch()
    apply_m2_m3()
