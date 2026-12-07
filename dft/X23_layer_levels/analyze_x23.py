"""X23 analysis (local, on fetched OUTCAR + LOCPOT + EIGENVAL + OSZICAR). mu = E_F - V_vac (PS1/X4 method).
Metallic test: number of bands crossing E_F (bands with eigenvalues on both sides of E_F over the k mesh, per spin)."""
import csv, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "PS1_reservoir_mu"))
from pymatgen.io.vasp import Locpot
HERE = os.path.dirname(os.path.abspath(__file__))
def efermi(outcar):
    ef = None
    for line in open(outcar):
        if "E-fermi" in line: ef = float(line.split()[2])
    return ef
def mu(d):
    lp = Locpot.from_file(os.path.join(d, "LOCPOT")); V = lp.get_average_along_axis(2); st = lp.structure; c = st.lattice.c
    z = np.arange(len(V)) * c / len(V); zz = st.cart_coords[:, 2] % c
    dist = np.min(np.abs((z[:, None] - zz[None, :] + c / 2) % c - c / 2), axis=1); far = dist >= dist.max() - 0.5
    return efermi(os.path.join(d, "OUTCAR")) - V[far].mean(), float(np.ptp(V[far]))
def crossing(d, ef):
    L = open(os.path.join(d, "EIGENVAL")).read().split("\n"); nsp = int(L[0].split()[3]); _, nk, nb = map(int, L[5].split())
    E = np.zeros((nk, nb, nsp)); i = 7
    for k in range(nk):
        i += 1
        for b in range(nb):
            E[k, b] = [float(x) for x in L[i].split()[1:1 + nsp]]; i += 1
        i += 1
    n = sum(int(((E[:, b, s] < ef).any()) and ((E[:, b, s] > ef).any())) for b in range(nb) for s in range(nsp))
    occ = E[E < ef].max(); emp = E[E > ef].min()
    return n, emp - occ
def mag(d):
    m = None
    for line in open(os.path.join(d, "OSZICAR")):
        if "mag=" in line: m = float(line.split("mag=")[1].split()[0])
    return m
def conv(d):
    t = open(os.path.join(d, "OUTCAR")).read(); return "aborting loop because EDIFF is reached" in t
rows = []
for r in csv.DictReader(open(os.path.join(HERE, "inputs_manifest.csv"))):
    d = os.path.join(HERE, "fetched", r["name"])
    if not os.path.exists(os.path.join(d, "LOCPOT")): print("missing", r["name"]); continue
    m, ptp = mu(d); ef = efermi(os.path.join(d, "OUTCAR")); n, gap = crossing(d, ef)
    rows.append(dict(name=r["name"], layer=r["layer"], kind=r["kind"], order=r["order"], mu_eV=round(m, 4), vac_ptp_meV=round(1000 * ptp, 2), bands_crossing=n,
                     gap_at_EF_eV=round(gap, 3), mag_muB=mag(d), converged=conv(d)))
with open(os.path.join(HERE, "x23_mu.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for r in rows: print(f"{r['name']:32s} {r['layer']:7s} {r['order']:8s} mu {r['mu_eV']:8.3f}  ptp {r['vac_ptp_meV']:5.2f} meV  crossing {r['bands_crossing']:2d}  mag {r['mag_muB']}  conv {r['converged']}")
