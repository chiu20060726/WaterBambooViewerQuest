#!/usr/bin/env python3
"""Compare swift.json (original iOS code) with csharp.json (Quest port Core).

Tracks are matched by id through a mapping built when each track is born:
Swift iterates index Sets in an unspecified order, so when several tracks are
born in the same frame their ids may be handed out in a different order. Every
other field must agree to ~1e-9 relative (in practice they are bit-identical).
"""
import json
import sys

TOL = 1e-9


def close(a, b):
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, bool) or isinstance(b, bool) or isinstance(a, str) or isinstance(b, str):
        return a == b
    if isinstance(a, list):
        return isinstance(b, list) and len(a) == len(b) and all(close(x, y) for x, y in zip(a, b))
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(close(a[k], b[k]) for k in a)
    return abs(a - b) <= TOL * max(1.0, abs(a), abs(b))


def maxdiff(a, b):
    if isinstance(a, list) and isinstance(b, list):
        return max([maxdiff(x, y) for x, y in zip(a, b)] + [0.0])
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        return abs(a - b)
    return 0.0


sw = json.load(open(sys.argv[1]))
cs = json.load(open(sys.argv[2]))
failures = []
worst = 0.0
n_steps = n_tracks = 0

# ---- tracker ----
for si, (s_steps, c_steps) in enumerate(zip(sw["tracker"], cs["tracker"])):
    if len(s_steps) != len(c_steps):
        failures.append(f"tracker[{si}]: {len(s_steps)} vs {len(c_steps)} steps")
        continue
    s2c, c2s = {}, {}
    for k, (a, b) in enumerate(zip(s_steps, c_steps)):
        n_steps += 1
        where = f"tracker[{si}] step {k} ({a['op']})"
        if a["op"] == "reset":
            s2c.clear()
            c2s.clear()
        unmapped_b = [t for t in b["tracks"] if t[0] not in c2s]
        for ta in a["tracks"]:
            if ta[0] in s2c:
                continue
            cand = [tb for tb in unmapped_b if close(ta[1:], tb[1:])]
            if not cand:
                failures.append(f"{where}: Swift track {ta[0]} has no C# counterpart: {ta}")
                break
            s2c[ta[0]], c2s[cand[0][0]] = cand[0][0], ta[0]
            unmapped_b.remove(cand[0])
        b_by_id = {t[0]: t for t in b["tracks"]}
        if len(a["tracks"]) != len(b["tracks"]):
            failures.append(f"{where}: {len(a['tracks'])} vs {len(b['tracks'])} tracks")
        for ta in a["tracks"]:
            n_tracks += 1
            tb = b_by_id.get(s2c.get(ta[0]))
            if tb is None or not close(ta[1:], tb[1:]):
                failures.append(f"{where}: track mismatch\n   swift {ta}\n   c#    {tb}")
            elif tb is not None:
                worst = max(worst, maxdiff(ta[1:], tb[1:]))
        da = sorted([s2c.get(t[0], -1)] + t[1:] for t in a["display"])
        db = sorted([t[0]] + t[1:] for t in b["display"])
        if not close(da, db):
            failures.append(f"{where}: display mismatch\n   swift {da}\n   c#    {db}")
        for key in ("active", "matched"):
            if key in a and sorted(s2c.get(i, -1) for i in a[key]) != sorted(b[key]):
                failures.append(f"{where}: {key} {a[key]} vs {b[key]}")
        if "unmatched" in a and not close(a["unmatched"], b["unmatched"]):
            failures.append(f"{where}: unmatched {a['unmatched']} vs {b['unmatched']}")

# ---- motion ----
motion_checks = 0
for i, (a, b) in enumerate(zip(sw["motion"], cs["motion"])):
    motion_checks += len(a)
    if a != b:
        failures.append(f"motion[{i}]: swift {a} vs c# {b}")

# ---- decode ----
for i, (a, b) in enumerate(zip(sw["decode"], cs["decode"])):
    if not close(a, b):
        failures.append(f"decode[{i}]:\n   swift {a}\n   c#    {b}")

print(f"tracker : {len(sw['tracker'])} scenarios, {n_steps} ops, {n_tracks} track states compared "
      f"(max |Δ| {worst:.3g})")
print(f"motion  : {len(sw['motion'])} sequences, {motion_checks} isMoving decisions compared")
print(f"decode  : {len(sw['decode'])} server replies compared (results, labels, error kinds and messages)")
if failures:
    print(f"\nFAILED — {len(failures)} difference(s):")
    for f in failures[:25]:
        print(" -", f)
    sys.exit(1)
print("\nPASS — the C# port matches the original Swift on every case.")
