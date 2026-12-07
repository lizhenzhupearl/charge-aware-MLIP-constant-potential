"""C2 round 5 (EXPERIMENTS 'code-independent control (Quantum ESPRESSO), PRE-REGISTRATION'):
pw.x inputs for the production Pt slabs ref_isoPt_D3 (vac 15.3 A) and ref_isoPt_D25 (vac 59.3 A), SG15 ONCV Pt."""
import os
from ase.io import read, write
for D in (3, 25):
    at = read(f"../data/ref_isoPt_D{D}/POSCAR")
    for ec in (60, 80):
        d = f"pt_D{D}_ec{ec}"; os.makedirs(d, exist_ok=True)
        inp = dict(control=dict(calculation="scf", prefix="pt", pseudo_dir="..", outdir="./tmp", tprnfor=False, disk_io="none"),
                   system=dict(ecutwfc=ec, ecutrho=4 * ec, occupations="smearing", smearing="mp", degauss=0.10 / 13.605693, nspin=1),
                   electrons=dict(conv_thr=1e-9, mixing_beta=0.2, mixing_mode="local-TF", electron_maxstep=300))
        write(f"{d}/pw.in", at, format="espresso-in", input_data=inp, pseudopotentials={"Pt": "Pt_ONCV_PBE-1.2.upf"}, kpts=(13, 13, 1))
        print(d, len(at), round(at.cell[2, 2], 3))
