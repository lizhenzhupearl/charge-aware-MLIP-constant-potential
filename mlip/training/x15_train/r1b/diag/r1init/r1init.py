"""Rebuild the R1 INITIAL model (before any optimizer step) by running the exact R1 run_train path (same argv, same
x15_r1_m2 patches, seed 2026101902) and intercepting mace_scf.utils.train: save model.state_dict(), then exit.
Run in r1b/diag/r1init (data -> ../../../r1/data); writes only here."""
import json, os, sys
R1 = "/path/to/repo/mlip/training/x15_train/r1"
sys.path.insert(0, "/path/to/repo/mlip/training/x15_tests"); sys.path.insert(0, R1)
import runpy, torch
import x15_patches as P
import x15_r1_m2 as M
M.apply_all_r1(os.path.join(R1, "m2_labels.json"), 2026101902)
import mace_scf.utils


class Done(Exception):
    pass


def saver(model, *a, **k):
    torch.save(model.state_dict(), "r1_init_state.pt")
    print("SAVED r1_init_state.pt", sum(p.numel() for p in model.parameters()), flush=True)
    raise Done()


mace_scf.utils.train = saver
for d in ("logs", "models", "checkpoints", "results"):
    os.makedirs(d, exist_ok=True)
sys.argv = ["run_train.py"] + json.load(open(os.path.join(R1, "r1_config.json")))["argv"]
rt = runpy.run_path("/path/to/repo/mlip/training/x14_macescf/src_mace_scf/scripts/run_train.py", run_name="x15_r1init")
try:
    rt["main"]()
except Done:
    pass
