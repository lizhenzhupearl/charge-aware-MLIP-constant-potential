"""X15 M1b candidates: an instrumented copy of x15_patches.converge_constant_charge_anderson (M1).
With M1B_CONFIG == x15_patches.M1_CONFIG and max_steps None it is the SAME algorithm (regression-tested in scf_diag.py);
in addition it records the per-graph residual mean|F(p)-p| at every iteration (last_info["res_hist"]).
Knobs (one at a time): history, beta, restart_factor, restart_grace, max_steps (overrides scf_options.num_scf_steps),
safe_solve (False = M1: a singular Anderson LSQ raises; True: skip the correction for that graph/step),
tot_floor (0 = M1; >0: |sum_i dq_i/dmu| floored at tot_floor in the Fukui projection and the Newton mu step),
mu_clamp (1.0 = M1; bound on |delta mu| per step).
"""
import logging
import torch
from mace.tools.scatter import scatter_sum
import mace_scf.electrostatics.fixed_point_scf as FPS
import mace_scf.electrostatics.fixed_point_runner as FPR
from mace_scf.electrostatics.fixed_point_state import SCFState
import x15_patches as P
from x15_patches import _per_graph_mean

M1B_CONFIG = dict(P.M1_CONFIG, max_steps=None, record=True)


def converge_constant_charge_m1b(model, data, local_state, initial_density, initial_fermi_level,
                                      scf_options, compute_force: bool = False):
    """Drop-in replacement for fixed_point_scf.converge_constant_charge (same signature/return)."""
    logger = logging.getLogger(__name__)
    cfg = M1B_CONFIG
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
        tau = float(cfg.get("tot_floor", 0.0))
        if tau > 0:   # M1b knob: regularised total softness (sign kept; exact zero -> negative, the physical sign)
            sgn = torch.where(tot.detach() > 0, torch.ones_like(tot), -torch.ones_like(tot))
            tot = torch.where(tot.detach().abs() < tau, sgn * tau, tot)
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

    res_hist = []
    n_singular = [0]
    nsteps = int(cfg['max_steps']) if cfg.get('max_steps') else nsteps
    for step_i in range(nsteps - 1):
        new, field_feats, dq_dmu = evaluate(p, mu)
        f = new - p
        res = _per_graph_mean(f.detach(), batch, num_graphs)
        final_change = res
        if cfg.get('record', True):
            res_hist.append(res.detach().cpu().numpy().copy())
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
                try:
                    gam = torch.linalg.solve(A, dF.T @ f[mask].reshape(-1))
                except torch._C._LinAlgError:
                    if not cfg.get("safe_solve", False):
                        raise
                    n_singular[0] += 1
                    continue                      # safe_solve: no Anderson correction for this graph this step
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
        mc = float(cfg.get("mu_clamp", 1.0))
        mu = mu + dmu.clamp(-mc, mc)
        if not compute_force:
            mu = mu.detach()
        p = p_new
        charges_history.append(p.detach().clone())
        if status == "diverged":
            break

    if len(charges_history) < 2:
        charges_history.append(p.detach().clone())
    logger.debug(f"anderson SCF {status} at step {terminated_step}, residual {final_change}, restarts {n_restarts}")
    converge_constant_charge_m1b.last_info = {"status": status, "steps": terminated_step + 1,
                                                   "residual": final_change.detach().clone(),
                                                   "restarts": n_restarts, "res_hist": res_hist,
                                                   "singular": n_singular[0]}
    return SCFState(density=p, fermi_level=mu, field_feats=field_feats,
                    charges_history=torch.stack(charges_history, dim=-1),
                    terminated_step=terminated_step, status=status, final_avg_abs_change=final_change)


converge_constant_charge_m1b.last_info = {}


def apply_m1b(**overrides):
    M1B_CONFIG.clear(); M1B_CONFIG.update(dict(P.M1_CONFIG, max_steps=None, record=True)); M1B_CONFIG.update(overrides)
    FPS.converge_constant_charge = converge_constant_charge_m1b
    FPR.converge_constant_charge = converge_constant_charge_m1b
