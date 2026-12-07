"""X15 run R1 launcher = R0 launcher (train_r0.py) + M2 layer losses, convention (A) (protocol sections 14, 15).
Differences from R0 (one variable: the M2 losses and what they need):
  * x15_r1_m2.apply_all_r1(): M1 + data patch as R0, plus the M2 label table (m2_labels.json), the spatial
    induced per-gap moment loss "layer_pair_moment", the layer-charge loss, and the grouped train batch sampler
    (each labelled stack together with its two isolated layers in one batch; option (a));
  * per-epoch M2 diagnostics (model Q / Q_ind and the per-gap delta implied by the model's P) in the
    "X15 epoch stats" lines (keys m2_*), from the training forward passes (non-EMA weights, before the update).
R0 description follows.
X15 run R0 launcher: MACE-SCF FixedPoint + M1 Anderson, energies + forces ONLY (stress off, user decision 2026-10-19) (no M2/M3 losses).

Protocol: mlip/X15_macescf_protocol.md sections 3-8, 13, 14. Engineering requirements (section 14):
  * x15_patches.apply_all() BEFORE any FixedPointSCFRunner / FixedPointWrapper is built (patches fixed_point_runner too);
  * no compiled mode (training goes through FixedPointWrapper, mode linearize_solve);
  * FixedPointWrapper fallbacks to unroll_scf are intercepted, counted and logged per epoch; the run aborts if
    more than FALLBACK_ABORT_FRAC of the training batches in any epoch fall back;
  * molID in arrays_keys.
Wall-clock stop: training stops at WALL_S seconds (daytime rule, 3 h incl. setup); the best (lowest validation
loss) checkpoint of each stage is what run_train.py reloads for the final tables / saved model.
"""
import json, logging, os, runpy, sys, time

T0 = time.time()
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, "/path/to/repo/mlip/training/x15_tests")
sys.path.insert(0, HERE)
SEED = 2026101902
WALL_S = float(os.environ.get("X15_WALL_S", 3 * 3600 - 15 * 60))   # leave 15 min for final tables / SCF summary
FALLBACK_ABORT_FRAC = 0.10

import torch  # noqa: E402
import x15_patches as P  # noqa: E402
import x15_r1_m2 as M  # noqa: E402

LOADER_INFO = M.apply_all_r1(os.path.join(HERE, "m2_labels.json"), SEED)   # M1 + data patch + M2 (A) + grouped sampler
LAB = json.load(open(os.path.join(HERE, "m2_labels.json")))["stacks"]
GROUP2NAME = {M.LABELS[n]["group"]: n for n in LAB}

import mace_scf.electrostatics.fixed_point_scf as FPS  # noqa: E402
import mace_scf.electrostatics.fixed_point_runner as FPR  # noqa: E402
from mace_scf.utils.model_training_wrappers import FixedPointWrapper  # noqa: E402
import mace_scf.utils  # noqa: E402

TRAINMOD = sys.modules["mace_scf.utils.train"]
assert FPR.converge_constant_charge is P.converge_constant_charge_anderson

# ------------------------------------------------------------------ SCF / fallback statistics
STATS = {"scf_calls": 0, "scf_graphs": 0, "scf_status": {}, "scf_steps_max": 0, "scf_steps_sum": 0, "restarts": 0,
         "fallback_unroll": 0, "fallback_reasons": [], "train_batches": 0}
EPOCH_LOG = []
_anderson = P.converge_constant_charge_anderson


def counting_anderson(*a, **k):
    r = _anderson(*a, **k)
    info = _anderson.last_info
    STATS["scf_calls"] += 1
    STATS["scf_status"][info["status"]] = STATS["scf_status"].get(info["status"], 0) + 1
    STATS["scf_steps_max"] = max(STATS["scf_steps_max"], info["steps"])
    STATS["scf_steps_sum"] += info["steps"]
    STATS["restarts"] += info["restarts"]
    return r


counting_anderson.last_info = {}
FPS.converge_constant_charge = counting_anderson
FPR.converge_constant_charge = counting_anderson

_orig_unroll = FixedPointWrapper._forward_unroll_scf
_orig_fallback = FixedPointWrapper._linearize_fallback_unroll


def _count_unroll(self, model, batch_dict, training, num_scf_steps=None):
    # In linearize_solve mode, _forward_unroll_scf is only ever reached as a fallback
    # (diverged SCF -> direct call; linear-solve failure / post-solve residual -> via _linearize_fallback_unroll).
    if self.mode == "linearize_solve":
        STATS["fallback_unroll"] += 1
        logging.warning("X15 TRAP: FixedPointWrapper fell back to unroll_scf (count %d)", STATS["fallback_unroll"])
    return _orig_unroll(self, model, batch_dict, training, num_scf_steps=num_scf_steps)


def _record_reason(self, model, batch_dict, training, reason):
    STATS["fallback_reasons"].append(reason[:300])
    return _orig_fallback(self, model, batch_dict, training, reason)


FixedPointWrapper._forward_unroll_scf = _count_unroll
FixedPointWrapper._linearize_fallback_unroll = _record_reason


# ------------------------------------------------------------------ wall clock + per-epoch logging
class TimeUp(Exception):
    pass


STOP = {"time_up": False, "aborted": None}
_orig_take_step = TRAINMOD.take_step
_orig_evaluate = TRAINMOD.evaluate
_orig_train = TRAINMOD.train
_epoch_mark = {"fb": 0, "batches": 0, "calls": 0, "t": time.time()}


def take_step(*a, **k):
    if time.time() - T0 > WALL_S:
        STOP["time_up"] = True
        raise TimeUp()
    STATS["train_batches"] += 1
    M.STATE["training_step"] = True
    try:
        return _orig_take_step(*a, **k)
    finally:
        M.STATE["training_step"] = False


def m2_epoch_summary():
    """last training-pass value per labelled stack in this epoch: Q/Q_ind and delta implied by the model's P."""
    last = {}
    for r in M.RECORD:
        last[r["group"]] = r
    M.RECORD.clear()
    out, qerr, derr = {}, [], []
    for gid, r in sorted(last.items()):
        s = LAB[GROUP2NAME[gid]]
        tag = f"{s['comp']}_D{s['D']:02d}"
        hh = s["h_c"] + s["h_a"]
        Pm = 0.5 * (r["PA"] + r["PB"])
        d_model = 2 * Pm / r["Q"] - hh if abs(r["Q"]) > 1e-12 else float("nan")
        out[f"m2_Qratio_{tag}"] = round(r["Q"] / s["Q_ind"], 4)
        out[f"m2_delta_{tag}"] = round(d_model, 3)
        out[f"m2_Prel_{tag}"] = round(Pm / s["P_ref"], 4)
        qerr.append(abs(r["Q"] / s["Q_ind"] - 1)); derr.append(abs(d_model - s["delta_ind"]))
    if last:
        out["m2_n_stacks_seen"] = len(last)
        out["m2_Q_relerr_max"] = round(max(qerr), 4)
        out["m2_delta_abserr_max"] = round(max(derr), 3)
    return out


def evaluate(*a, **k):
    loader = k.get("data_loader")
    out = _orig_evaluate(*a, **k)
    # the first evaluate call after the training batches of an epoch is the validation call
    nb = STATS["train_batches"] - _epoch_mark["batches"]
    if nb > 0:
        nfb = STATS["fallback_unroll"] - _epoch_mark["fb"]
        rec = {"t_min": round((time.time() - T0) / 60, 2), "train_batches": nb, "fallbacks": nfb,
               "scf_calls": STATS["scf_calls"] - _epoch_mark["calls"], "scf_status_cum": dict(STATS["scf_status"]),
               "scf_steps_max_cum": STATS["scf_steps_max"], "valid_loss": float(out[0]),
               "valid_mae_e_meV_per_atom": float(out[1].get("mae_e_per_atom", float("nan"))) * 1000,
               "valid_mae_f_meV_A": float(out[1].get("mae_f", float("nan"))) * 1000,
               "epoch_time_s": round(time.time() - _epoch_mark["t"], 1)}
        rec.update(m2_epoch_summary())
        EPOCH_LOG.append(rec)
        logging.info("X15 epoch stats: %s", json.dumps(rec))
        json.dump({"stats": STATS, "epochs": EPOCH_LOG}, open(os.path.join(HERE, "r1_scf_stats.json"), "w"), indent=1)
        _epoch_mark.update(fb=STATS["fallback_unroll"], batches=STATS["train_batches"], calls=STATS["scf_calls"], t=time.time())
        if len(EPOCH_LOG) > 1 and nfb > FALLBACK_ABORT_FRAC * nb:
            STOP["aborted"] = f"fallback fraction {nfb}/{nb} > {FALLBACK_ABORT_FRAC}"
            raise RuntimeError("X15 abort: " + STOP["aborted"])
    return out


def train(*a, **k):
    if LOADER_INFO["made"] != 1:
        raise RuntimeError(f"X15 R1: expected exactly one grouped train loader, got {LOADER_INFO['made']}")
    if STOP["time_up"]:
        logging.info("X15: wall-clock limit reached; skipping stage")
        return
    try:
        return _orig_train(*a, **k)
    except TimeUp:
        logging.info("X15: wall-clock limit reached after %.1f min; stopping training (best checkpoint kept)",
                     (time.time() - T0) / 60)


TRAINMOD.take_step = take_step
TRAINMOD.evaluate = evaluate
mace_scf.utils.train = train

# ------------------------------------------------------------------ run_train.py arguments
for _d in ("logs", "models", "checkpoints", "results"):
    os.makedirs(os.path.join(HERE, _d), exist_ok=True)
CFG = json.load(open(os.path.join(HERE, os.environ.get("X15_CONFIG", "r1_config.json"))))
sys.argv = ["run_train.py"] + CFG["argv"]
logging.getLogger().setLevel(logging.INFO)
rt = runpy.run_path("/path/to/repo/mlip/training/x14_macescf/src_mace_scf/scripts/run_train.py", run_name="x15_r1")
try:
    rt["main"]()
finally:
    STATS["wall_min"] = round((time.time() - T0) / 60, 2)
    STATS["time_up"] = STOP["time_up"]
    STATS["aborted"] = STOP["aborted"]
    STATS["train_loaders_grouped"] = LOADER_INFO["made"]
    STATS["m2_skipped_eval_stacks"] = M.STATE["skipped_eval_stacks"]
    json.dump({"stats": STATS, "epochs": EPOCH_LOG}, open(os.path.join(HERE, "r1_scf_stats.json"), "w"), indent=1)
    print("X15 R1 done", json.dumps({k: v for k, v in STATS.items() if k != "fallback_reasons"}))
