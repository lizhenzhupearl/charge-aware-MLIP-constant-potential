"""Compare state dicts: max |diff| over all tensors, and the parameter blocks that differ."""
import sys, torch


def load(p):
    s = torch.load(p, map_location="cpu", weights_only=False)
    if isinstance(s, dict) and "model" in s and not any(torch.is_tensor(v) for v in s.values()):
        s = s["model"]
    return s


def cmp(a_path, b_path, label):
    a, b = load(a_path), load(b_path)
    ka, kb = set(a), set(b)
    common = sorted(ka & kb)
    diffs = []
    for k in common:
        x, y = a[k], b[k]
        if not torch.is_tensor(x):
            continue
        if x.shape != y.shape:
            diffs.append((k, float("inf"), "shape"))
            continue
        if x.numel() == 0:
            continue
        d = float((x.double() - y.double()).abs().max())
        if d > 0:
            diffs.append((k, d, ""))
    print(f"== {label}: keys a {len(ka)} b {len(kb)} common {len(common)} only_a {len(ka - kb)} only_b {len(kb - ka)}")
    print(f"   tensors differing: {len(diffs)} / {len(common)}; max |diff| {max([d for _, d, _ in diffs], default=0.0):.3e}")
    for k, d, n in sorted(diffs, key=lambda t: -t[1])[:8]:
        print(f"     {k:70s} {d:.3e} {n}")
    for k in sorted(ka - kb)[:5]:
        print("     only in a:", k)
    for k in sorted(kb - ka)[:5]:
        print("     only in b:", k)


for i in range(1, len(sys.argv), 3):
    cmp(sys.argv[i], sys.argv[i + 1], sys.argv[i + 2])
