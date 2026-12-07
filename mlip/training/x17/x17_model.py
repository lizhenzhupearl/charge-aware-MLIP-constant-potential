"""X17: variational multipole charge-equilibration model (protocol mlip/X17_variational_multipole_protocol.md, §2/§4).

E[x; R] = E_loc(R) + sum_i [ chi_i q_i + 1/2 eta_i q_i^2 - e_i . p_i + 1/2 |p_i|^2 / alpha_i ] + E_Coul[x]
x_i = (q_i, p_i) = Gaussian monopole + dipole coefficients in the MACE-SCF / graph_longrange layout (e3nn order: q, y, z, x),
sigma and Coulomb kernel identical to MACE-SCF FixedPoint (the MACEQEq built from the same argv has the same
GTOElectrostaticEnergy: density_max_l 1, smearing 1.5, same k-space cutoff, same pbc handling).
x is the minimiser of E at fixed total charge Q0 of each graph:
    (H + J) x + b = mu c ,  c . x = Q0
with H = diag(eta_i, 1/alpha_i x3), b = (chi_i, -e_i), c = (1, 0, 0, 0) per atom, J = d^2 E_Coul / dx^2 (autograd,
exact for a quadratic E_Coul). chi_i, eta_i (MACEQEq enegs / hardness readouts), e_i (new 1o readouts), alpha_i (new 0e
readouts) are equivariant functions of the local environment. eta, alpha > 0 by softplus + floor (unique minimiser).
The backbone (embedding, interactions, products, energy readouts, E0s) is that of a MACEQEq instance built by
run_train_utils.build_model with the R1 argv and --model MACEQEq; nothing in mace-scf is modified.
Outputs follow the MACE-SCF FixedPoint dict where used downstream (energy, forces, density_coefficients, fermi_level,
electrostatic_energy, site_energy, contributions)."""
import torch
from e3nn import o3
from mace.modules import LinearReadoutBlock
from mace.modules.utils import get_edge_vectors_and_lengths, get_outputs
from mace.tools.scatter import scatter_sum
from graph_longrange.kspace import compute_k_vectors_flat
from graph_longrange.utils import permute_to_e3nn_convention
from scipy.constants import pi


class X17(torch.nn.Module):
    def __init__(self, qeq_model, hidden_irreps, eta0=2.0, eta_floor=0.05, alpha0=0.5, alpha_floor=1e-3, dipoles=True):
        super().__init__()
        self.m = qeq_model                       # MACEQEq: backbone + enegs/hardness readouts + coulomb_energy
        self.dipoles = dipoles
        hidden_irreps = o3.Irreps(hidden_irreps)
        self.e_readouts = torch.nn.ModuleList([LinearReadoutBlock(hidden_irreps, o3.Irreps("1x1o")) for _ in self.m.interactions])
        self.a_readouts = torch.nn.ModuleList([LinearReadoutBlock(hidden_irreps, o3.Irreps("1x0e")) for _ in self.m.interactions])
        self.eta_floor, self.alpha_floor = eta_floor, alpha_floor
        # softplus offsets so that a zero readout gives eta0 / alpha0
        self.register_buffer("eta_shift", torch.tensor(float(torch.log(torch.expm1(torch.tensor(eta0 - eta_floor))))))
        self.register_buffer("alpha_shift", torch.tensor(float(torch.log(torch.expm1(torch.tensor(alpha0 - alpha_floor))))))
        for blk in list(self.e_readouts) + list(self.a_readouts):          # start from no dipole drive / default alpha
            for p in blk.parameters():
                torch.nn.init.zeros_(p)
        for blk in self.m.hardness_readouts:                                  # start from eta0 everywhere
            for p in blk.parameters():
                torch.nn.init.zeros_(p)

    # ------------------------------------------------------------------ backbone (copied from MACEQEq.forward)
    def site_parameters(self, data, positions):
        m = self.m
        num_graphs = data["ptr"].numel() - 1
        node_heads = data["head"][data["batch"]] if "head" in data else torch.zeros_like(data["batch"])
        arange = torch.arange(positions.shape[0], device=positions.device)
        node_e0 = m.atomic_energies_fn(data["node_attrs"])[arange, node_heads]
        e0 = scatter_sum(src=node_e0, index=data["batch"], dim=-1, dim_size=num_graphs)
        node_feats = m.node_embedding(data["node_attrs"])
        vectors, lengths = get_edge_vectors_and_lengths(positions=positions, edge_index=data["edge_index"], shifts=data["shifts"])
        edge_attrs = m.spherical_harmonics(permute_to_e3nn_convention(vectors))
        edge_feats, cutoff = m.radial_embedding(lengths, data["node_attrs"], data["edge_index"], m.atomic_numbers)
        energies = [e0]
        chi = torch.zeros(positions.shape[0], dtype=positions.dtype, device=positions.device)
        hraw = torch.zeros_like(chi); araw = torch.zeros_like(chi); evec = torch.zeros(positions.shape[0], 3, dtype=positions.dtype, device=positions.device)
        for interaction, product, readout, er, hr, dr, ar in zip(m.interactions, m.products, m.readouts, m.enegs_readouts,
                                                                 m.hardness_readouts, self.e_readouts, self.a_readouts):
            node_feats, sc = interaction(node_attrs=data["node_attrs"], node_feats=node_feats, edge_attrs=edge_attrs,
                                         edge_feats=edge_feats, edge_index=data["edge_index"], cutoff=cutoff)
            node_feats = product(node_feats=node_feats, sc=sc, node_attrs=data["node_attrs"])
            energies.append(scatter_sum(src=readout(node_feats).squeeze(-1), index=data["batch"], dim=-1, dim_size=num_graphs))
            chi = chi + er(node_feats).squeeze(-1)
            hraw = hraw + hr(node_feats).squeeze(-1)
            evec = evec + dr(node_feats)                 # 1x1o in e3nn order (y, z, x), same as the density layout
            araw = araw + ar(node_feats).squeeze(-1)
        eta = self.eta_floor + torch.nn.functional.softplus(hraw + self.eta_shift)
        alpha = self.alpha_floor + torch.nn.functional.softplus(araw + self.alpha_shift)
        return torch.stack(energies, dim=-1), chi, eta, evec, alpha

    # ------------------------------------------------------------------ constrained solve, one graph at a time
    def coulomb_graph(self, x, pos, cell, pbc):
        rcell = 2 * pi * torch.linalg.inv_ex(cell.mT)[0]
        vol = torch.linalg.det(cell.view(-1, 3, 3)).abs()
        kv, kn2, kb, k0 = compute_k_vectors_flat(self.m.kspace_cutoff, cell.view(-1, 3, 3), rcell.view(-1, 3, 3))
        b = torch.zeros(pos.shape[0], dtype=torch.int64, device=pos.device)
        return self.m.coulomb_energy(k_vectors=kv, k_norm2=kn2, k_vector_batch=kb, k0_mask=k0, source_feats=x,
                                     node_positions=pos, batch=b, volume=vol, pbc=pbc.view(-1, 3))

    def solve_graph(self, pos, cell, pbc, chi, eta, evec, alpha, q0):
        n = pos.shape[0]
        ncomp = 4 if self.dipoles else 1
        dt, dev = pos.dtype, pos.device
        x0 = torch.zeros(n, 4, dtype=dt, device=dev, requires_grad=True)
        ec = self.coulomb_graph(x0, pos, cell, pbc)
        g = torch.autograd.grad(ec, x0, create_graph=True)[0].reshape(-1)          # = J x (linear in x)
        eye = torch.eye(4 * n, dtype=dt, device=dev)
        J = torch.vmap(lambda v: torch.autograd.grad(g, x0, v, create_graph=True, retain_graph=True)[0].reshape(-1),
                       randomness="same", chunk_size=32)(eye)                          # [4n, 4n], symmetric
        idx = torch.arange(4 * n, device=dev).view(n, 4)[:, :ncomp].reshape(-1)    # active components
        J = J[idx][:, idx]
        hdiag = torch.cat([eta.view(n, 1), (1.0 / alpha).view(n, 1).expand(n, 3)], dim=1)[:, :ncomp].reshape(-1)
        bvec = torch.cat([chi.view(n, 1), -evec], dim=1)[:, :ncomp].reshape(-1)
        cvec = torch.zeros(n, ncomp, dtype=dt, device=dev); cvec[:, 0] = 1.0; cvec = cvec.reshape(-1)
        A = J + torch.diag(hdiag)
        m = A.shape[0]
        K = torch.zeros(m + 1, m + 1, dtype=dt, device=dev)
        K[:m, :m] = A; K[:m, m] = -cvec; K[m, :m] = cvec
        rhs = torch.cat([-bvec, q0.view(1).to(dt)])
        sol = torch.linalg.solve(K, rhs)
        xs = torch.zeros(n, 4, dtype=dt, device=dev)
        xs = xs.reshape(-1).index_put((idx,), sol[:m]).view(n, 4)
        return xs, sol[m]                                                               # multipoles, mu (eV per e)

    def forward(self, data, training=False, compute_force=True, compute_virials=False, compute_stress=False, **kw):
        if training:
            for p in self.parameters():
                p.requires_grad = True
        positions = data["positions"]
        positions.requires_grad_(compute_force)
        num_graphs = data["ptr"].numel() - 1
        contributions, chi, eta, evec, alpha = self.site_parameters(data, positions)
        xs, mus, ecs = [], [], []
        for gi in range(num_graphs):
            sl = slice(int(data["ptr"][gi]), int(data["ptr"][gi + 1]))
            cell = data["cell"][3 * gi: 3 * gi + 3]
            pbc = data["pbc"][3 * gi: 3 * gi + 3] if data["pbc"].numel() == 3 * num_graphs else data["pbc"]
            q0 = data["total_charge"][gi] if "total_charge" in data else torch.zeros((), dtype=positions.dtype)
            x, mu = self.solve_graph(positions[sl], cell, pbc, chi[sl], eta[sl], evec[sl], alpha[sl], q0)
            xs.append(x); mus.append(mu)
            ecs.append(self.coulomb_graph(x, positions[sl], cell, pbc).reshape(()))
        x = torch.cat(xs, dim=0)
        q, p = x[:, 0], x[:, 1:]
        site = chi * q + 0.5 * eta * q * q - (evec * p).sum(-1) + 0.5 * (p * p).sum(-1) / alpha
        site_e = scatter_sum(site, data["batch"], dim=0, dim_size=num_graphs)
        e_coul = torch.stack(ecs)
        energy = contributions.sum(-1) + site_e + e_coul
        displacement = torch.zeros((num_graphs, 3, 3), dtype=positions.dtype, device=positions.device)
        forces, _, _, _, _ = get_outputs(energy=energy, positions=positions, displacement=displacement, cell=data["cell"],
                                         training=training, compute_force=compute_force, compute_virials=compute_virials,
                                         compute_stress=compute_stress)
        return {"energy": energy, "forces": forces, "contributions": contributions, "density_coefficients": x,
                "fermi_level": torch.stack(mus), "electrostatic_energy": e_coul, "site_energy": site_e,
                "chi": chi, "eta": eta, "e_drive": evec, "alpha": alpha}
