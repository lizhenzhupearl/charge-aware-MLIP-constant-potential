"""X18 arm L: evaluate MACE-LES models (E/F only) on the reference stacks. Run in the x18_les environment.
usage: python x18_les_eval.py pn|c2 out.json run_dir [run_dir ...]
Reports, per gap D: E_int (model, DFT), latent layer charge of the cation layer in the stack and in the isolated layer, their
difference (the induced latent charge), and the net latent charge of the cell. DFT references are read from our own result.json."""
import json, os, sys, glob
import numpy as np
from ase import Atoms
from ase.io import read
from mace.calculators import MACECalculator

SYS, OUT, RUNS = sys.argv[1], sys.argv[2], sys.argv[3:]
B = "/path/to/repo"
RAW = os.environ.get("X18_RAW", f"{B}/dft")


def geoms():
    if SYS == "pn":
        ref = json.load(open(f"{B}/mlip/x17/step3c/full_r75/result.json"))["eval"]
        for comp, cat in (("LaFeAsO", ("La", "O")), ("CaFeAsF", ("Ca", "F"))):
            for r in ref[comp]:
                st = read(f"{RAW}/X2_physics_probe/{comp}/D{r['D']:+06.2f}/POSCAR")
                ic = [i for i, s in enumerate(st.get_chemical_symbols()) if s in cat]
                yield comp, r["D"], st, ic, r["Q"] / r["Q_ratio"], {"dft": r["Eint_dft"]}
    else:
        D0 = f"{B}/mlip/x17c2/data"
        raw = json.load(open(f"{D0}/c2_raw.json")); raw = {k[5:]: v for k, v in raw.items() if "error" not in v}
        ref = json.load(open(f"{B}/mlip/x17c2/L-raw_s2026101902/result.json"))["eval"]["AlPt"]
        for r in ref:
            v = raw[f"ref_stack_D{r['D']}"]; st = Atoms(v["symbols"], positions=v["positions"], cell=v["cell"], pbc=True)
            ic = [i for i, s in enumerate(st.get_chemical_symbols()) if s == "Al"]
            yield "AlPt", r["D"], st, ic, r["Q_dft"], {"dft_raw": r["Eint_dft_raw"], "dft_corr": r["Eint_dft_corr"]}


def one(calc, a):
    b = calc._atoms_to_batch(a.copy())                      # the calculator does not pass latent_charges to results
    out = calc.models[0](b.to_dict(), compute_force=False, compute_stress=False, training=False)
    return float(out["energy"].detach().cpu().reshape(-1)[0]), out["latent_charges"].detach().cpu().numpy().reshape(-1)


ALL = {}
for run in RUNS:
    mp = [p for p in glob.glob(f"{run}/*.model") if "compiled" not in p and "stagetwo" not in p]
    sw = glob.glob(f"{run}/*_stagetwo.model")
    mp = sw[0] if sw else mp[0]
    calc = MACECalculator(model_paths=mp, device="cuda", default_dtype="float64")
    rows = []
    print("==", run, "model", os.path.basename(mp))
    print("   comp D | E_int model | DFT | Q_lat cation layer: stack, isolated, induced | Q_DFT | net latent charge of the stack cell")
    for comp, D, st, ic, Qd, Ed in geoms():
        ia = [i for i in range(len(st)) if i not in ic]
        es, qs = one(calc, st); ec, qc = one(calc, st[ic]); ea, qa = one(calc, st[ia])
        row = dict(comp=comp, D=D, Eint=1000 * (es - ec - ea), Q_stack=float(qs[ic].sum()), Q_iso=float(qc.sum()), Q_iso_an=float(qa.sum()),
                   Q_ind=float(qs[ic].sum() - qc.sum()), Q_dft=Qd, Q_net=float(qs.sum()), max_abs_q=float(np.abs(qs).max()),
                   max_dq_atom=float(max(np.abs(qs[ic] - qc).max(), np.abs(qs[ia] - qa).max())), **{"Eint_" + k: v for k, v in Ed.items()})
        rows.append(row)
        print(f"   {comp} {D:2d} | {row['Eint']:9.1f} | " + " / ".join(f"{v:8.1f}" for v in Ed.values()) +
              f" | {row['Q_stack']:+.4f} {row['Q_iso']:+.4f} {row['Q_ind']:+.2e} (max per-atom change {row['max_dq_atom']:.1e}) | {Qd:.4f} | {row['Q_net']:+.4f}")
    ALL[run] = rows
json.dump(ALL, open(OUT, "w"), indent=1)
