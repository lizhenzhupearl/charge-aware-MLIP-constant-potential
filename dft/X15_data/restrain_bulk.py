"""X15 update (user 2026-10-15: random strain ±5%): regenerate the NOT-yet-submitted bulk configs with strain in [-5, +5] %
(rattle unchanged: sigma in [0.03, 0.08] A). Already submitted: LaFeAsO/bulk/b000-b019 (±3 %), kept as is. Seed 2026101501."""
import numpy as np
from ase.io import read, write
rng = np.random.default_rng(2026101501); X2 = "../X2_physics_probe"; n = 0
for comp, start in [("LaFeAsO", 20), ("CaFeAsF", 0)]:
    b0 = read(f"{X2}/{comp}/D+00.00/POSCAR")
    for i in range(start, 80):
        a = b0.copy(); e = rng.uniform(-0.05, 0.05, 3)
        a.set_cell(a.cell.array * (1 + e)[:, None], scale_atoms=True)
        a.positions += rng.normal(0, rng.uniform(0.03, 0.08), a.positions.shape)
        write(f"{comp}/bulk/b{i:03d}/POSCAR", a, format="vasp", direct=True, sort=False); n += 1
print(n, "bulk configs regenerated with ±5 % strain")
