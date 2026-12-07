"""Build wave-2 job list (everything not in wave 1 or the timing probe). Light scripting (login node OK)."""
dirs = [l.strip() for l in open("data_dirs.txt") if l.strip()]
sub = set()
for l in open("wave1_submitted.txt"):
    sub.update(l.split())
sub.update(["data/stack_D6_r0", "data/bulk_Pt_r0.06_0"])          # timing probe
rest = [d for d in dirs if d not in sub]
groups = {"stk": [d for d in rest if "/stack_D" in d or "/contact_D" in d],
          "refstk": [d for d in rest if "/ref_stack_D" in d],
          "slab": [d for d in rest if "/slab_" in d],
          "bulk": [d for d in rest if "/bulk_" in d],
          "small": [d for d in rest if "/ref_iso" in d or "/chg_iso" in d]}
spec = {"stk": (2, "09:00:00"), "refstk": (3, "06:00:00"), "slab": (5, "08:00:00"), "bulk": (4, "10:00:00"), "small": (8, "05:00:00")}
lines = []
for g, ds in groups.items():
    n, wt = spec[g]
    for i in range(0, len(ds), n):
        lines.append("C2%s_%d|%s|%s" % (g, i // n, wt, " ".join(ds[i:i + n])))
open("wave2_jobs.txt", "w").write("\n".join(lines) + "\n")
print({g: len(v) for g, v in groups.items()}, "points;", len(lines), "jobs; total", sum(len(v) for v in groups.values()))
