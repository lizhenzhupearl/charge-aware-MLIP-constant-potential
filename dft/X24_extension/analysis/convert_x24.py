"""X24 data conversion (protocol mlip/X24_extension_protocol.md section 4.1; approved 2026-11-13). Run under PBS on the HPC cluster.
parse() and poscar_check() copied unchanged from mlip/x15_train/convert.py (X15 R0): energy = free energy TOTEN, forces from
the TOTAL-FORCE block, stress in the ASE convention (cross-checked against the 'Total' line), convergence = exactly one
'aborting loop because EDIFF is reached' + 'General timing'.
Differences from convert.py, all forced by the new data:
  * molID by atom INDEX (make_x24_data.py convention: atoms 1-8 cation layer, 9-16 anion layer), not by element
    (Bi sits in both layers of Bi2O2_Fe2Bi2). Isolated layers: cation 0, anion 1, as before.
  * families bulk / sep / scan (no 'dense'); ref/ isolated layers grouped with the scan stack at the same D (as X4 with X2).
  * charged label/ layers are not E/F data (as B2): skipped.
  * the group <comp>/scan/D+12.00 is put in valid first (held-out gap, as in the old split); the rest as convert.py
    (grouped, stratified by (compound, family), 0.1/0.1 valid/test, seed 2026111301; D > 15 -> test_extrap).
  * isolated atoms: kept also when not converged (Co, Ni; user accepted 2026-11-13), flagged in the manifest.
Old LaFeAsO/CaFeAsF data are not touched; they are concatenated unchanged on the GPU server.
Usage: python convert_x24.py <X24 dir> <out dir>"""
import glob, json, os, re, sys
import numpy as np
from ase.io import read, write

X, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
SEED = 2026111301
FRAC = {"valid": 0.1, "test": 0.1}
D_MAX = 15.0
COMPS = ["Bi2O2_Cr2As2", "Bi2O2_Fe2Bi2", "Pb2F2_Ni2As2", "Pb2F2_Cr2Si2", "Y2O2_Co2As2", "La2O2_Pd2As2"]


def parse(d):
    oc = f"{d}/OUTCAR"
    txt = open(oc).read()
    n_ab = txt.count("aborting loop because EDIFF is reached")
    ok = n_ab == 1 and "General timing" in txt
    m = re.findall(r"free  energy   TOTEN\s+=\s+([-\d.]+)\s+eV", txt)
    F = float(m[-1]) if m else None
    at = read(oc, format="vasp-out", index=-1)
    forces = at.get_forces()
    try:
        stress = at.get_stress(voigt=True)
    except Exception:
        stress = None
    mt = re.findall(r"^\s+Total\s+([-\d.\s]+)$", txt, re.M)
    if stress is not None and mt:
        tot = np.array(mt[-1].split()[:6], float)
        V = at.get_volume()
        s_ev = -tot / V
        s_ase = np.array([stress[0], stress[1], stress[2], stress[5], stress[3], stress[4]])
        if np.max(np.abs(s_ev - s_ase)) > 2e-4:
            raise RuntimeError(f"stress mismatch {d}: {s_ev} vs {s_ase}")
    return ok, n_ab, F, at, forces, stress


def poscar_check(d, at):
    p = read(f"{d}/POSCAR", format="vasp")
    if p.get_chemical_symbols() != at.get_chemical_symbols():
        raise RuntimeError(f"species order mismatch {d}")
    dp = at.get_scaled_positions() - p.get_scaled_positions()
    dp -= np.round(dp)
    if np.abs(dp).max() > 1e-5 or np.abs(at.cell.array - p.cell.array).max() > 1e-5:
        raise RuntimeError(f"OUTCAR geometry != POSCAR {d}")


names = [l.strip() for l in open(f"{X}/all_dirs.txt") if l.strip() and "/label/" not in l]
records, dropped, atom_flags = [], [], {}
for name in names:
    d = f"{X}/{name}"
    if not os.path.exists(f"{d}/OUTCAR") or "General timing" not in open(f"{d}/OUTCAR").read():
        dropped.append(dict(name=name, reason="no finished OUTCAR")); continue
    ok, n_ab, F, at, forces, stress = parse(d)
    parts = name.split("/")
    if parts[0] == "atoms":
        if F is None:
            dropped.append(dict(name=name, reason="no energy")); continue
        atom_flags[parts[1]] = dict(converged=bool(ok), n_ediff=n_ab)
        ctype, D, comp, group = "atom", None, None, None
    else:
        if not ok or F is None:
            dropped.append(dict(name=name, reason=f"not converged (EDIFF-reached count {n_ab})")); continue
        comp, kind, leaf = parts
        if kind == "scan":
            ctype, D = "x24stack", float(leaf[1:]); group = f"{comp}/scan/{leaf}"
        elif kind == "ref":
            dd, tag = leaf.split("_"); ctype, D = f"x24ref_{tag}", float(dd[1:]); group = f"{comp}/scan/{dd}"
        elif kind == "bulk":
            ctype, D, group = "bulk", 0.0, f"{comp}/bulk/{leaf}"
        elif kind == "sep":
            ctype, D, group = "sep", float(leaf.split("_D")[1]), f"{comp}/sep/{leaf}"
        elif kind == "iso":
            sid, dd, tag = leaf.split("_"); ctype, D, group = f"iso_{tag}", float(dd[1:]), f"{comp}/sep/{sid}_{dd}"
        else:
            raise ValueError(name)
    poscar_check(d, at)
    n = len(at)
    if ctype == "atom":
        mol = np.zeros(n, dtype=int)
    elif ctype.endswith("_cation"):
        assert n == 8, name; mol = np.zeros(n, dtype=int)
    elif ctype.endswith("_anion"):
        assert n == 8, name; mol = np.ones(n, dtype=int)
    else:
        assert n == 16, name; mol = np.array([0] * 8 + [1] * 8, dtype=int)
    a = at.copy(); a.calc = None
    a.info = {"REF_energy": F, "config_type": ctype, "compound": comp or "atom", "source": "X24", "name": name,
              "total_charge": 0.0, "fermi_level": 0.0, "external_field": np.zeros(3)}
    if D is not None: a.info["D"] = D
    if group is not None: a.info["group"] = group
    a.arrays["REF_forces"] = forces
    a.arrays["molID"] = mol
    is_iso = ctype.startswith(("iso_", "x24ref_")) or ctype == "atom"
    if stress is not None and not is_iso:
        a.info["REF_stress"] = stress
    records.append(a)

E0 = {int(a.numbers[0]): a.info["REF_energy"] for a in records if a.info["config_type"] == "atom"}
assert len(E0) == 8, E0
family = lambda a: a.info["group"].split("/")[1]
rng = np.random.default_rng(SEED)
pool = [a for a in records if a.info["config_type"] != "atom" and a.info["D"] <= D_MAX + 1e-6]
test_extrap = [a for a in records if a.info["config_type"] != "atom" and a.info["D"] > D_MAX + 1e-6]
assign = {}
for comp in COMPS:
    for fam in ("bulk", "sep", "scan"):
        st = [a for a in pool if a.info["compound"] == comp and family(a) == fam]
        size = {}
        for a in st: size[a.info["group"]] = size.get(a.info["group"], 0) + 1
        gs = sorted(size); gs = [gs[i] for i in rng.permutation(len(gs))]
        forced = f"{comp}/scan/D+12.00"
        if fam == "scan":
            assert forced in size, comp
            gs.remove(forced); gs = [forced] + gs
        it = iter(gs)
        for nm in ("valid", "test"):
            target, n = int(round(FRAC[nm] * len(st))), 0
            while n < target:
                g = next(it); assign[g] = nm; n += size[g]
        for g in it: assign[g] = "train"
train = [a for a in pool if assign[a.info["group"]] == "train"]
valid = [a for a in pool if assign[a.info["group"]] == "valid"]
test = [a for a in pool if assign[a.info["group"]] == "test"]
assert not ({a.info["group"] for a in test_extrap} & set(assign))
key = lambda a: a.info["name"]
st_, sv, ss, sx = ({key(a) for a in l} for l in (train, valid, test, test_extrap))
assert len(st_) + len(sv) + len(ss) + len(sx) == len([a for a in records if a.info["config_type"] != "atom"])
assert not (st_ & sv) and not (st_ & ss) and not (sv & ss) and not ((st_ | sv | ss) & sx)
G = [{a.info["group"] for a in l} for l in (train, valid, test)]
assert not (G[0] & G[1]) and not (G[0] & G[2]) and not (G[1] & G[2]), "source-geometry leakage"
for nm, lst in (("train", train), ("valid", valid), ("test", test), ("test_extrap", test_extrap)):
    write(f"{OUT}/x24_{nm}.xyz", lst, format="extxyz")
write(f"{OUT}/x24_atoms.xyz", [a for a in records if a.info["config_type"] == "atom"], format="extxyz")


def counts(lst):
    c = {}
    for a in lst:
        k = f"{a.info['compound']}:{a.info['config_type']}"; c[k] = c.get(k, 0) + 1
    return dict(sorted(c.items()))


man = {"seed": SEED, "rule": "as mlip/x15_train/convert.py; molID by index; <comp>/scan/D+12.00 forced to valid; labels skipped",
       "n_parsed": len(records) + len(dropped), "dropped": dropped, "E0s": E0, "atoms": atom_flags,
       "counts": {"train": counts(train), "valid": counts(valid), "test": counts(test), "test_extrap": counts(test_extrap)},
       "n": {"train": len(train), "valid": len(valid), "test": len(test), "test_extrap": len(test_extrap)},
       "train": sorted(st_), "valid": sorted(sv), "test": sorted(ss), "test_extrap": sorted(sx)}
json.dump(man, open(f"{OUT}/x24_split_manifest.json", "w"), indent=1)
print(json.dumps({k: man[k] for k in ("n", "dropped", "E0s", "atoms")}, indent=1))
