"""X15 wandb logger for MACE-SCF runs (live sidecar or offline backfill). Never touches the training process.

Sources (all written by the training run itself):
  results/<name>_run-<seed>_train.txt  MACE json lines: mode "opt" = one record per optimizer step (training loss, grad norm),
                                       mode "eval" = validation metrics once per epoch (logged twice by MACE; first is used)
  <log> (default r0_train.log)         "X15 epoch stats: {json}" lines from train_r0.py (SCF calls / status / fallbacks),
                                       each followed by the "INFO: Epoch N: ..." line that identifies its epoch
One wandb step per epoch (step = epoch). An epoch is logged once its eval record exists and either its SCF stats line exists
or the run is finished. Training and validation loss use the same weighted loss, so they are comparable within a stage; the
stage switch (s0 -> s1: energy weight 1 -> 1000, lr 0.01 -> 0.001) makes both jump.
Polls every 30 s, re-parsing the (small) files; exits after "INFO: Done" appears in the log, or after 15 min without growth.

R1 extension: every "m2_*" key of the epoch-stats line (train_r1.py: per labelled stack Q/Q_ind, model delta from the
per-gap pair P, P/P_ref; max |Q/Q_ind - 1| and max |delta - delta_ind|) is logged as m2/<key without the m2_ prefix>.
Config file: r1_config.json if present, else r0_config.json.
Usage: python wandb_sidecar.py <run_dir> <run_name> [log_name] [--offline-backfill]
"""
import glob, json, os, re, sys, time
import numpy as np
import wandb

args = [a for a in sys.argv[1:] if not a.startswith("--")]
RUN_DIR, NAME = args[0], args[1]
LOG = os.path.join(RUN_DIR, args[2] if len(args) > 2 else "r1_train.log")
BACKFILL = "--offline-backfill" in sys.argv
PROJECT = "x15-macescf"

cfg = {}
try:
    cf = os.path.join(RUN_DIR, "r1_config.json")
    c = json.load(open(cf if os.path.exists(cf) else os.path.join(RUN_DIR, "r0_config.json")))
    a = c["argv"]
    cfg = {a[i][2:]: a[i + 1] for i in range(len(a) - 1) if a[i].startswith("--") and not a[i + 1].startswith("--")}
    cfg["schedule"] = c["schedule"]
    cfg["m2_weights"] = c.get("m2_weights")
    m = json.load(open(os.path.join(RUN_DIR, "data/split_manifest.json")))
    cfg["split_n"] = m["n"]; cfg["split_rule"] = m.get("split_rule"); cfg["split_seed"] = m["seed"]
except Exception as e:  # config is a convenience; never block the logging on it
    cfg["config_error"] = repr(e)
s0_end = None
if isinstance(cfg.get("schedule"), dict):
    s0_end = {s["name"]: s["end"] for s in cfg["schedule"].values()}.get("s0")

re_stats = re.compile(r"X15 epoch stats: (\{.*\})\s*$")
re_epoch = re.compile(r"INFO: Epoch (\d+): ")


def parse():
    tr = sorted(glob.glob(os.path.join(RUN_DIR, "results", "*_train.txt")))
    opt, ev = {}, {}
    if tr:
        for line in open(tr[-1]):
            try:
                r = json.loads(line)
            except ValueError:
                continue                                  # partially written last line
            e = r.get("epoch")
            if r.get("mode") == "opt":
                opt.setdefault(e, []).append(r)
            elif r.get("mode") == "eval" and e not in ev:
                ev[e] = r
    stats, pending, done = {}, None, False
    if os.path.exists(LOG):
        for line in open(LOG):
            if "INFO: Done" in line:
                done = True
            ms = re_stats.search(line)
            if ms:
                pending = json.loads(ms.group(1)); continue
            me = re_epoch.search(line)
            if me and pending is not None:
                stats[int(me.group(1))] = pending; pending = None
    return opt, ev, stats, done


def row(ep, opt, ev, st):
    r = {"epoch": ep, "stage": 0 if s0_end is None or ep <= s0_end else 1}
    o = opt.get(ep, [])
    if o:
        L = np.array([x["loss"] for x in o]); G = np.array([x.get("grad_norm_before_clip", np.nan) for x in o])
        r.update({"train/loss_mean": float(L.mean()), "train/loss_min": float(L.min()), "train/loss_max": float(L.max()),
                  "train/loss_median": float(np.median(L)), "train/grad_norm_mean": float(np.nanmean(G)),
                  "train/grad_clip_frac": float(np.mean([bool(x.get("grad_clip_applied")) for x in o])),
                  "train/n_steps": len(o)})
    e = ev.get(ep)
    if e:
        r["valid/loss"] = e["loss"]
        for k, scale, unit in (("rmse_e_per_atom", 1e3, "meV_atom"), ("mae_e_per_atom", 1e3, "meV_atom"),
                               ("rmse_f", 1e3, "meV_A"), ("mae_f", 1e3, "meV_A"), ("q95_f", 1e3, "meV_A"),
                               ("rmse_fermi_level", 1.0, "eV"), ("mae_fermi_level", 1.0, "eV"),
                               ("rmse_charges", 1.0, "e"), ("rmse_local_dipoles", 1.0, "eA"),
                               ("rmse_total_charge", 1.0, "e")):
            if e.get(k) is not None:
                r[f"valid/{k}_{unit}"] = e[k] * scale
    if st:
        s = st.get("scf_status_cum", {})
        r.update({"time/epoch_s": st.get("epoch_time_s"), "time/elapsed_min": st.get("t_min"),
                  "scf/fallbacks_epoch": st.get("fallbacks"), "scf/calls_epoch": st.get("scf_calls"),
                  "scf/converged_cum": s.get("converged", 0), "scf/max_steps_reached_cum": s.get("max_steps_reached", 0),
                  "scf/steps_max_cum": st.get("scf_steps_max_cum")})
        r.update({"m2/" + k[3:]: v for k, v in st.items() if k.startswith("m2_") and isinstance(v, (int, float))})
    return {k: v for k, v in r.items() if v is not None}


run = wandb.init(project=PROJECT, name=NAME, id=NAME.replace("_", "-"), resume="allow", config=cfg, dir=RUN_DIR,
                 tags=["E+F+M2(A)", "split-0.8/0.1/0.1"] + (["backfill"] if BACKFILL else ["live"]),
                 notes="R1 = R0 + M2 layer losses (convention A, protocol s15). m2/* = training-pass values per labelled stack. train/* = mean over optimizer steps of the epoch; valid/* = MACE eval on the validation split. "
                       "Stage switch s0->s1 changes the loss weights, so loss curves jump there.")
next_ep = run.step or 0
last_size, last_growth = -1, time.time()
while True:
    opt, ev, stats, done = parse()
    for ep in sorted(ev):
        if ep < next_ep:
            continue
        if ep not in stats and not (done or BACKFILL):
            break                                          # wait for this epoch's SCF stats line
        wandb.log(row(ep, opt, ev, stats.get(ep)), step=ep)
        next_ep = ep + 1
    if done or BACKFILL:
        break
    size = sum(os.path.getsize(p) for p in [LOG] + glob.glob(os.path.join(RUN_DIR, "results", "*_train.txt")) if os.path.exists(p))
    if size != last_size:
        last_size, last_growth = size, time.time()
    elif time.time() - last_growth > 900:
        break
    time.sleep(30)
run.summary["logger_exit"] = "training Done" if done else ("backfill" if BACKFILL else "idle > 15 min")
wandb.finish()
