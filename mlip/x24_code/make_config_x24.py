"""X24 config = the published config (x15_train/r1b/r1_config.json, used by x17_common.build) with three changes forced by the
new data: train/valid/test files -> mlip/x24/data, E0s for 14 elements (old 6 unchanged + 8 from the X24 isolated atoms),
--name. Everything else (architecture, schedule entries, sigma, k-space factor) unchanged; r_max is set by --r_max 7.5 at run time
as for the published model. avg_num_neighbors is recomputed by build() from the new train set (compute_avg_num_neighbors)."""
import json, os
H = os.path.dirname(os.path.abspath(__file__))
c = json.load(open("/path/to/repo/mlip/training/x15_train/r1b/r1_config.json"))
a = list(c["argv"])
E0 = {int(k): v for k, v in json.load(open("/path/to/repo/mlip/training/x15_train/data/split_manifest.json"))["E0s"].items()}
new = {int(k): v for k, v in json.load(open(os.path.join(H, "data/x24_split_manifest.json")))["E0s"].items()}
assert not set(E0) & set(new); E0.update(new); assert len(E0) == 14
for k, v in (("--train_file", "train.xyz"), ("--valid_file", "valid.xyz"), ("--test_file", "test.xyz")):
    a[a.index(k) + 1] = os.path.join(H, "data", v)
a[a.index("--E0s") + 1] = repr(E0); a[a.index("--name") + 1] = "x24"
c["argv"] = a; c["x24_note"] = __doc__
json.dump(c, open(os.path.join(H, "x24_config.json"), "w"), indent=1)
print({k: a[a.index(k) + 1] for k in ("--train_file", "--E0s", "--r_max", "--atomic_multipoles_smearing_width")})
