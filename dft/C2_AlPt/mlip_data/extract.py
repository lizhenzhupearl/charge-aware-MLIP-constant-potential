"""C2 MLIP port (protocol 'C2 MLIP training with error-source separation' §D): per single point, positions/cell/species
(POSCAR), forces (OUTCAR, via ASE) and TOTEN (free energy, regex, the convention of x17_eval.dft_E) -> c2_raw.json."""
import json, re, sys
from ase.io import read
out = {}
for d in open(sys.argv[1]).read().split():
    try:
        txt = open(f"{d}/OUTCAR").read()
        if "aborting loop because EDIFF" not in txt:
            out[d] = dict(error="not converged"); continue
        at = read(f"{d}/OUTCAR", index=-1)
        p = read(f"{d}/POSCAR")
        assert at.get_chemical_symbols() == p.get_chemical_symbols()
        out[d] = dict(symbols=p.get_chemical_symbols(), positions=p.positions.tolist(), cell=p.cell.array.tolist(),
                      forces=at.get_forces().tolist(), TOTEN=float(re.findall(r"free  energy   TOTEN\s+=\s+([-\d.]+)", txt)[-1]),
                      nelect=float(re.findall(r"NELECT\s+=\s+([\d.]+)", txt)[0]))
    except Exception as e:
        out[d] = dict(error=repr(e))
json.dump(out, open("mlip_data/c2_raw.json", "w"))
print(len(out), "dirs;", sum("error" in v for v in out.values()), "errors:", {k: v["error"] for k, v in out.items() if "error" in v})
