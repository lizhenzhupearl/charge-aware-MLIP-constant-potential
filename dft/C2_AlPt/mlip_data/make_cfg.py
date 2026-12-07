"""C2 training configs for x17_common.build (X17_CFG): the R1 argv with only the data files, E0s and name changed (§D)."""
import json, sys
R1 = "/path/to/repo/mlip/training/x15_train/r1b/r1_config.json"
DIR = sys.argv[1]                                             # /path/to/repo/mlip/training/x17c2/data
cfg = json.load(open(R1)); E0 = json.load(open(f"{DIR}/E0s.json"))
for v in ("raw", "corr"):
    a = list(cfg["argv"])
    def put(k, val): a[a.index(k) + 1] = val
    put("--name", f"x17c2_{v}")
    for s in ("train", "valid", "test"): put(f"--{s}_file", f"{DIR}/{v}/{s}.xyz")
    put("--E0s", "{" + ", ".join(f"{int(z)}: {e:.8f}" for z, e in E0.items()) + "}")
    json.dump(dict(cfg, argv=a), open(f"{DIR}/config_{v}.json", "w"), indent=1)
    print(v, a[a.index("--E0s") + 1])
