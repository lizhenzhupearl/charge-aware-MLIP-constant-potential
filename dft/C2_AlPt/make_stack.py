"""C2 geometry: Al(111) 5L | gap D | Pt(111) 5L | gap D (periodic, two equal gaps), (2x2) in-plane, common a_hex.
Registry: one fcc(111) ABC column of 10 layers (Al bottom 5, Pt top 5); each block keeps its own bulk interplanar
spacing a/sqrt(3) (in-plane strained, no Poisson relaxation; single points). D = distance between outer atomic planes.
Isolated slabs = the stack with the other metal removed, same cell (as X4)."""
import numpy as np
from ase.build import fcc111


def stack(a_al, a_pt, D, nl=5, size=2):
    a_c = 0.5 * (a_al + a_pt)                                  # common fcc constant -> a_hex = a_c / sqrt(2)
    col = fcc111("Al", size=(size, size, 2 * nl), a=a_c, vacuum=0.0, orthogonal=False)
    tags = col.get_tags()                                       # ASE: tag 1 = top layer ... tag 2nl = bottom
    layer = 2 * nl - tags                                       # 0 = bottom
    z = np.zeros(len(col)); d_al, d_pt = a_al / np.sqrt(3), a_pt / np.sqrt(3)
    for i, L in enumerate(layer):
        z[i] = L * d_al if L < nl else (nl - 1) * d_al + D + (L - nl) * d_pt
    sym = ["Al" if L < nl else "Pt" for L in layer]
    col.set_chemical_symbols(sym)
    pos = col.get_positions(); pos[:, 2] = z; col.set_positions(pos)
    t = (nl - 1) * (d_al + d_pt)
    cell = col.get_cell(); cell[2] = [0, 0, t + 2 * D]; col.set_cell(cell); col.set_pbc(True)
    col.positions[:, 2] += 0.5 * D                               # centre: half gap below the Al bottom plane
    return col


def isolated(at, el):
    return at[[i for i, s in enumerate(at.get_chemical_symbols()) if s == el]]


if __name__ == "__main__":
    s = stack(4.04, 3.97, 6.0)
    z = np.sort(np.unique(np.round(s.positions[:, 2], 3)))
    print(len(s), s.get_chemical_formula(), "c =", round(s.cell[2, 2], 3), "planes:", z)
    print("in-plane a_hex", round(np.linalg.norm(s.cell[0]) / 2, 4))
