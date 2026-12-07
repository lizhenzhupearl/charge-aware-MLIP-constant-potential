"""Planar-integrated induced layer charge of the X17 model (protocol mlip/X17_planarQ_protocol.md, section 2).
Q_planar = sum_i sum_images [ dq_i (Phi(b_i) - Phi(a_i)) + dp_z,i (g(a_i) - g(b_i)) ],  dx = x(stack) - x(isolated layer),
a_i = z_lo - z_i, b_i = z_hi - z_i, z_lo / z_hi = gap midplanes bounding the cation layer (layer 0), sigma = 1.5 A.
Same definition as the DFT label (induced density integrated from the layer centre to the two gap midplanes).
The weights depend on the geometry only, so Q_planar is linear in the multipoles."""
import math
import torch
SIG = 1.5


def _cm(v, c):
    return (torch.atan2(torch.sin(2 * math.pi * v / c).mean(), torch.cos(2 * math.pi * v / c).mean()) / (2 * math.pi) * c) % c


def setup(ref, role, grp, gl, ROLE, sig=SIG):
    """per labelled stack row s: dict(i_s, i_p, wq, wp, lo, hi, g_up, g_dn, same_order). Requires c || z."""
    G = ref["ptr"].numel() - 1; pos = ref["positions"].detach(); out = {}
    for s in range(G):
        if int(role[s]) != ROLE["stack"]:
            continue
        cat = [j for j in range(G) if grp[j] == grp[s] and int(role[j]) == ROLE["iso_cation"]]
        an = [j for j in range(G) if grp[j] == grp[s] and int(role[j]) == ROLE["iso_anion"]]
        assert len(cat) == 1 and len(an) == 1, (s, cat, an)
        cell = ref["cell"][3 * s: 3 * s + 3].detach(); c = cell[2, 2]
        assert float(cell[2, :2].abs().max()) < 1e-8 and float(cell[:2, 2].abs().max()) < 1e-8
        i_s = torch.arange(int(ref["ptr"][s]), int(ref["ptr"][s + 1]), device=pos.device)
        layer = gl[i_s] - 2 * s
        i_p = torch.zeros_like(i_s); same = True
        for lay, j in ((0, cat[0]), (1, an[0])):
            jj = torch.arange(int(ref["ptr"][j]), int(ref["ptr"][j + 1]), device=pos.device)
            sel = torch.where(layer == lay)[0]
            assert len(sel) == len(jj), (s, lay, len(sel), len(jj))
            assert float((ref["cell"][3 * j: 3 * j + 3] - cell).abs().max()) < 1e-8
            d = pos[i_s[sel]][:, None, :] - pos[jj][None, :, :]
            f = d @ torch.linalg.inv(cell); f = f - torch.round(f); dist = (f @ cell).norm(dim=-1)
            k = dist.argmin(dim=1)
            assert float(dist.gather(1, k[:, None]).max()) < 1e-4 and len(set(k.tolist())) == len(k), (s, lay, float(dist.min(dim=1)[0].max()))
            same &= bool((k == torch.arange(len(k), device=k.device)).all())
            i_p[sel] = jj[k]
        z = pos[i_s, 2] % c; rel = lambda v, z0: (v - z0 + c / 2) % c - c / 2
        zc, za = _cm(z[layer == 0], c), _cm(z[layer == 1], c)
        rc, ra = rel(z[layer == 0], zc), rel(z[layer == 1], za)
        g_up = ((za + ra.min()) - (zc + rc.max())) % c; g_dn = ((zc + rc.min()) - (za + ra.max())) % c
        lo, hi = rc.min() - g_dn / 2, rc.max() + g_up / 2
        r = rel(z, zc); wq = torch.zeros_like(r); wp = torch.zeros_like(r)
        Phi = lambda u: 0.5 * (1.0 + torch.erf(u / (sig * math.sqrt(2.0))))
        gau = lambda u: torch.exp(-0.5 * (u / sig) ** 2) / (math.sqrt(2.0 * math.pi) * sig)
        for k in (-1, 0, 1):
            a, b = lo - r - k * c, hi - r - k * c
            wq = wq + Phi(b) - Phi(a); wp = wp + gau(a) - gau(b)
        out[s] = dict(i_s=i_s, i_p=i_p, wq=wq, wp=wp, lo=float(lo), hi=float(hi), g_up=float(g_up), g_dn=float(g_dn), same_order=same,
                      zc=float(zc), c=float(c))
    return out


def planar_Q(S, x, rows):
    """[len(rows)] planar-integrated induced charge of the cation layer; x = density_coefficients (q, y, z, x)."""
    return torch.stack([(S[s]["wq"] * (x[S[s]["i_s"], 0] - x[S[s]["i_p"], 0]) + S[s]["wp"] * (x[S[s]["i_s"], 2] - x[S[s]["i_p"], 2])).sum() for s in rows])


# ---------------------------------------------------------------------------------------------------------------------
# X19 (mlip/X19_pair_per_gap_protocol.md): induced potential difference between the two layer centres, linear in the multipoles.
EPS0 = 5.5263494e-3


def setup_dphi(ref, S, gl, nz=8000, sig=SIG):
    """adds to S[s]: fq, fp (weights so that dphi = sum fq*dq + fp*dp_z), area, gap (g_up). Same planar method as
    x17_eval.planar_phi / gap_and_delta (Gaussian monopoles and z-dipoles, images -1, 0, +1, FFT Poisson, G = 0 dropped)."""
    pos = ref["positions"].detach()
    for s, d in S.items():
        cell = ref["cell"][3 * s: 3 * s + 3].detach(); c = cell[2, 2]
        A = torch.linalg.norm(torch.linalg.cross(cell[0], cell[1]))
        i_s = d["i_s"]; layer = gl[i_s] - 2 * s
        zz = pos[i_s, 2] % c
        zc, za = _cm(zz[layer == 0], c), _cm(zz[layer == 1], c)
        z = torch.arange(nz, dtype=pos.dtype, device=pos.device) * c / nz
        nq = torch.zeros(len(i_s), nz, dtype=pos.dtype, device=pos.device); npz = torch.zeros_like(nq)
        for k in (-1, 0, 1):
            u = z[None, :] - zz[:, None] - k * c
            g = torch.exp(-0.5 * (u / sig) ** 2) / (math.sqrt(2 * math.pi) * sig)
            nq = nq + g; npz = npz + (u / sig ** 2) * g
        G = 2 * math.pi * torch.fft.fftfreq(nz, d=float(c) / nz).to(pos.device, pos.dtype)

        def phi_of(n):
            nk = torch.fft.fft((n / A).to(torch.complex128), dim=1); ph = torch.zeros_like(nk)
            ph[:, 1:] = nk[:, 1:] / (G[1:] ** 2) / EPS0
            return torch.real(torch.fft.ifft(ph, dim=1))

        def at(phi, z0):                                             # linear interpolation on the periodic grid, as np.interp
            x = (z0 / (c / nz)); i = torch.floor(x).long() % nz; f = x - torch.floor(x)
            return phi[:, i] * (1 - f) + phi[:, (i + 1) % nz] * f

        pq, pp = phi_of(nq), phi_of(npz)
        d["fq"] = (at(pq, zc) - at(pq, za)).detach(); d["fp"] = (at(pp, zc) - at(pp, za)).detach()
        d["area"] = float(A)
    return S


def dphi(S, x, rows):
    """[len(rows)] induced potential difference phi(cation-layer centre) - phi(anion-layer centre), in V."""
    return torch.stack([(S[s]["fq"] * (x[S[s]["i_s"], 0] - x[S[s]["i_p"], 0]) + S[s]["fp"] * (x[S[s]["i_s"], 2] - x[S[s]["i_p"], 2])).sum() for s in rows])
