"""X17-3: X17 + the local third-order invariants of the multipole Taylor expansion (audit 2026-10-24, Step 1).

site_i = chi q + 1/2 eta q^2 - e.p + 1/2 |p|^2/alpha  +  1/6 Gamma q^3 + 1/2 q^2 (w.p) + 1/2 kappa q |p|^2
Gamma, kappa: 0e readouts; w: 1o readout; all zero-init, so the initial model is exactly X17.
x* = local minimiser at fixed total charge, found by damped Newton on the bordered system from the X17 (linear)
solution; the physical branch is the one continuously connected to the second-order solution (as in DFTB3).
Gradients: one implicit-differentiation step at x* with the Jacobian K detached,
    (x, mu) = (x*, mu*) - K^-1 F(x*, mu*; theta, R),   F = [dE/dx - mu c ; c.x - Q0]
which is exact at convergence for dx/dtheta, dx/dR, keeps c.x = Q0 identically, and gives Hellmann-Feynman forces.
A convexity margin of the local 4x4 Hessian blocks is returned (lambda_min per atom) for the convexity barrier; J is PSD."""
import torch
from e3nn import o3
from mace.modules import LinearReadoutBlock
from x17_model import X17


class X17_3(X17):
    def __init__(self, qeq_model, hidden_irreps, third_order=True, newton_tol=1e-11, newton_maxit=50, **kw):
        super().__init__(qeq_model, hidden_irreps, **kw)
        self.third_order = third_order
        self.newton_tol, self.newton_maxit = newton_tol, newton_maxit
        hidden_irreps = o3.Irreps(hidden_irreps)
        mk = lambda ir: torch.nn.ModuleList([LinearReadoutBlock(hidden_irreps, o3.Irreps(ir)) for _ in self.m.interactions])
        self.g_readouts, self.k_readouts, self.w_readouts = mk("1x0e"), mk("1x0e"), mk("1x1o")
        for blk in list(self.g_readouts) + list(self.k_readouts) + list(self.w_readouts):
            for p in blk.parameters():
                torch.nn.init.zeros_(p)
        self._feats = None

    # third-order parameters from the same node features: re-run the backbone loop with hooks would duplicate work, so
    # the readouts are evaluated on the per-interaction node features captured in site_parameters
    def site_parameters(self, data, positions):
        feats = []
        hooks = [prod.register_forward_hook(lambda mod, inp, out: feats.append(out)) for prod in self.m.products]
        try:
            res = super().site_parameters(data, positions)
        finally:
            for h in hooks:
                h.remove()
        n = positions.shape[0]
        G = torch.zeros(n, dtype=positions.dtype, device=positions.device); K = torch.zeros_like(G)
        W = torch.zeros(n, 3, dtype=positions.dtype, device=positions.device)
        if self.third_order:
            for f, gr, kr, wr in zip(feats, self.g_readouts, self.k_readouts, self.w_readouts):
                G = G + gr(f).squeeze(-1); K = K + kr(f).squeeze(-1); W = W + wr(f)
        self._third = (G, K, W)
        return res

    @staticmethod
    def site_energy(x, chi, eta, ev, al, G, K, W):
        q, p = x[:, 0], x[:, 1:]
        pp = (p * p).sum(-1)
        return (chi * q + 0.5 * eta * q * q - (ev * p).sum(-1) + 0.5 * pp / al
                + G * q ** 3 / 6.0 + 0.5 * q * q * (W * p).sum(-1) + 0.5 * K * q * pp)

    @staticmethod
    def site_grad_hess(x, chi, eta, ev, al, G, K, W):
        q, p = x[:, 0], x[:, 1:]
        wp, pp = (W * p).sum(-1), (p * p).sum(-1)
        gq = chi + eta * q + 0.5 * G * q * q + q * wp + 0.5 * K * pp
        gp = -ev + p / al.unsqueeze(-1) + 0.5 * (q * q).unsqueeze(-1) * W + (K * q).unsqueeze(-1) * p
        n = x.shape[0]
        H = torch.zeros(n, 4, 4, dtype=x.dtype, device=x.device)
        H[:, 0, 0] = eta + G * q + wp
        off = q.unsqueeze(-1) * W + K.unsqueeze(-1) * p
        H[:, 0, 1:] = off; H[:, 1:, 0] = off
        H[:, 1:, 1:] = torch.diag_embed((1.0 / al + K * q).unsqueeze(-1).expand(n, 3))
        return torch.cat([gq.unsqueeze(-1), gp], dim=1), H

    def coulomb_J(self, pos, cell, pbc):
        n = pos.shape[0]
        x0 = torch.zeros(n, 4, dtype=pos.dtype, device=pos.device, requires_grad=True)
        with torch.enable_grad():
            ec = self.coulomb_graph(x0, pos.detach(), cell, pbc)
            g = torch.autograd.grad(ec, x0, create_graph=True)[0].reshape(-1)
            eye = torch.eye(4 * n, dtype=pos.dtype, device=pos.device)
            J = torch.vmap(lambda v: torch.autograd.grad(g, x0, v, retain_graph=True)[0].reshape(-1),
                           randomness="same", chunk_size=32)(eye)
        return J.detach()

    def solve_graph3(self, pos, cell, pbc, chi, eta, evec, alpha, G, K, W, q0):
        n = pos.shape[0]
        ncomp = 4 if self.dipoles else 1
        dt, dev = pos.dtype, pos.device
        idx = torch.arange(4 * n, device=dev).view(n, 4)[:, :ncomp].reshape(-1)
        m = idx.numel()
        cvec = torch.zeros(n, 4, dtype=dt, device=dev); cvec[:, 0] = 1.0; cvec = cvec.reshape(-1)[idx]
        P = [t.detach() for t in (chi, eta, evec, alpha, G, K, W)]
        J = self.coulomb_J(pos, cell, pbc)[idx][:, idx]
        q0 = q0.detach().to(dt).view(())

        def F_and_K(xa, mu):                              # xa: active vector [m]
            xf = torch.zeros(4 * n, dtype=dt, device=dev).index_put((idx,), xa).view(n, 4)
            gl, Hl = self.site_grad_hess(xf, *P)
            Hfull = torch.zeros(4 * n, 4 * n, dtype=dt, device=dev)
            Hfull = Hfull + torch.block_diag(*Hl)
            A = J + Hfull[idx][:, idx]
            F = torch.cat([J @ xa + gl.reshape(-1)[idx] - mu * cvec, (cvec @ xa - q0).view(1)])
            Km = torch.zeros(m + 1, m + 1, dtype=dt, device=dev)
            Km[:m, :m] = A; Km[:m, m] = -cvec; Km[m, :m] = cvec
            return F, Km, Hl

        with torch.no_grad():
            # start: second-order solution (third-order terms off)
            gl0, Hl0 = self.site_grad_hess(torch.zeros(n, 4, dtype=dt, device=dev), P[0], P[1], P[2], P[3],
                                           torch.zeros_like(P[4]), torch.zeros_like(P[5]), torch.zeros_like(P[6]))
            K0 = torch.zeros(m + 1, m + 1, dtype=dt, device=dev)
            K0[:m, :m] = J + torch.block_diag(*Hl0)[idx][:, idx]; K0[:m, m] = -cvec; K0[m, :m] = cvec
            s = torch.linalg.solve(K0, torch.cat([-gl0.reshape(-1)[idx], q0.view(1)]))
            xa, mu = s[:m], s[m]
            it, nrm = 0, float("nan")
            F, Km, Hl = F_and_K(xa, mu)
            if self.third_order:
                for it in range(self.newton_maxit):
                    nrm = float(F.norm())
                    if nrm < self.newton_tol:
                        break
                    d = torch.linalg.solve(Km, -F)
                    t = 1.0
                    while True:                            # backtracking on the residual norm
                        xn, mn = xa + t * d[:m], mu + t * d[m]
                        Fn, Kn, Hn = F_and_K(xn, mn)
                        if float(Fn.norm()) < (1 - 1e-4 * t) * nrm or t < 1e-4:
                            break
                        t *= 0.5
                    xa, mu, F, Km, Hl = xn, mn, Fn, Kn, Hn
                nrm = float(F.norm())
        self.last_newton = dict(iters=it, resid=nrm)
        # implicit step with gradients (theta via chi..W, R via the Coulomb term)
        outer_grad = torch.is_grad_enabled()
        with torch.enable_grad():                           # dE/dx is needed even when the caller runs under no_grad
            xl = torch.zeros(4 * n, dtype=dt, device=dev).index_put((idx,), xa).view(n, 4).requires_grad_(True)
            e_x = self.site_energy(xl, chi, eta, evec, alpha, G, K, W).sum() + self.coulomb_graph(xl, pos, cell, pbc).sum()
            gx = torch.autograd.grad(e_x, xl, create_graph=outer_grad)[0].reshape(-1)[idx]
        Fg = torch.cat([gx - mu * cvec, (cvec @ xa - q0).view(1)])
        step = torch.linalg.solve(Km, Fg)
        xs = torch.zeros(4 * n, dtype=dt, device=dev).index_put((idx,), xa - step[:m]).view(n, 4)
        return xs, mu - step[m]

    def forward(self, data, training=False, compute_force=True, compute_virials=False, compute_stress=False, **kw):
        from mace.modules.utils import get_outputs
        from mace.tools.scatter import scatter_sum
        if training:
            for p in self.parameters():
                p.requires_grad = True
        positions = data["positions"]
        positions.requires_grad_(compute_force)
        num_graphs = data["ptr"].numel() - 1
        contributions, chi, eta, evec, alpha = self.site_parameters(data, positions)
        G, K, W = self._third
        xs, mus, ecs, its = [], [], [], []
        for gi in range(num_graphs):
            sl = slice(int(data["ptr"][gi]), int(data["ptr"][gi + 1]))
            cell = data["cell"][3 * gi: 3 * gi + 3]
            pbc = data["pbc"][3 * gi: 3 * gi + 3] if data["pbc"].numel() == 3 * num_graphs else data["pbc"]
            q0 = data["total_charge"][gi] if "total_charge" in data else torch.zeros((), dtype=positions.dtype)
            x, mu = self.solve_graph3(positions[sl], cell, pbc, chi[sl], eta[sl], evec[sl], alpha[sl],
                                           G[sl], K[sl], W[sl], q0)
            xs.append(x); mus.append(mu); its.append(self.last_newton)
            ecs.append(self.coulomb_graph(x, positions[sl], cell, pbc).reshape(()))
        x = torch.cat(xs, dim=0)
        site = self.site_energy(x, chi, eta, evec, alpha, G, K, W)
        # convexity margin of each local block [[a, b^T], [b, d I]] (differentiable, no degenerate eigvalsh):
        # PD  <=>  d > 0 and a - |b|^2 / d > 0
        _, Hl = self.site_grad_hess(x, chi, eta, evec, alpha, G, K, W)
        a, b, d = Hl[:, 0, 0], Hl[:, 0, 1:], Hl[:, 1, 1]
        lam = torch.minimum(d, a - (b * b).sum(-1) / d) if self.dipoles else a
        site_e = scatter_sum(site, data["batch"], dim=0, dim_size=num_graphs)
        e_coul = torch.stack(ecs)
        energy = contributions.sum(-1) + site_e + e_coul
        displacement = torch.zeros((num_graphs, 3, 3), dtype=positions.dtype, device=positions.device)
        forces, _, _, _, _ = get_outputs(energy=energy, positions=positions, displacement=displacement, cell=data["cell"],
                                         training=training, compute_force=compute_force, compute_virials=compute_virials,
                                         compute_stress=compute_stress)
        return {"energy": energy, "forces": forces, "contributions": contributions, "density_coefficients": x,
                "fermi_level": torch.stack(mus), "electrostatic_energy": e_coul, "site_energy": site_e,
                "chi": chi, "eta": eta, "e_drive": evec, "alpha": alpha, "gamma": G, "kappa": K, "w_drive": W,
                "lambda_min": lam, "newton": its}
