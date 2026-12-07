"""X18 arm C: build the atomic-charge label files. A training-split structure is labelled if a Hirshfeld rerun with the same
species order, cell and positions (1e-3 A, periodic) exists and its gap is D <= 15, D != 12 (protocol, 2026-11-10 16:50).
Usage: python x18_make_qlab.py hirshfeld_all.json train.xyz out.json"""
import json, re, sys, collections
import numpy as np
from ase.io import read
H = json.load(open(sys.argv[1])); TR = read(sys.argv[2], ":"); out = []; stat = collections.Counter(); used = set()
HL = [(k, v, np.array(v["cell"]), np.array(v["positions"])) for k, v in H.items()]
for a in TR:
    sy = a.get_chemical_symbols(); hit = None
    for k, v, cell, pos in HL:
        if v["symbols"] != sy or np.abs(cell - a.cell.array).max() > 1e-3: continue
        d = (pos - a.positions) @ np.linalg.inv(cell); d -= np.round(d)
        if np.abs(d @ cell).max() < 1e-3: hit = (k, v); break
    if hit is None: stat["no Hirshfeld rerun"] += 1; continue
    k, v = hit; m = re.search(r"D\+?(-?\d+(?:\.\d+)?)", k); D = float(m.group(1)) if m else None
    if D is None: stat["no D in name: " + k] += 1; continue
    if D > 15 or abs(D - 12) < 1e-6: stat[f"excluded D={D:g}"] += 1; continue
    assert k not in used, k; used.add(k)
    out.append(dict(name=a.info.get("name", k), hname=k, D=D, symbols=sy, positions=a.positions.tolist(), cell=a.cell.array.tolist(), q=v["q"]))
    stat["labelled " + re.sub(r"_s\d+|_D.*", "", k)] += 1
json.dump(out, open(sys.argv[3], "w"))
print(len(TR), "training structures;", len(out), "labelled;", sum(len(r["q"]) for r in out), "atoms")
for k, n in sorted(stat.items()): print("  ", n, k)
print("  D values:", sorted(collections.Counter(r["D"] for r in out).items()))
