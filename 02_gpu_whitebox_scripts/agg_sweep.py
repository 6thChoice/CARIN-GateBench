import json, numpy as np
from pathlib import Path
SW = Path("/root/autodl-tmp/heart_interpret_v2/runs/sweep")
rows, traj = {}, {}
for p in sorted(SW.glob("*.jsonl")):
    recs, tr = [], []
    for line in open(p):
        d = json.loads(line)
        (tr if "batch_traj" in d else recs).append(d["batch_traj"] if "batch_traj" in d else d)
    rows[p.stem] = recs; traj[p.stem] = tr
def rate(rs, k): return sum(r[k] for r in rs)/max(1, len(rs))
hdr = "%d %s" % (1, "")
print("%-32s %4s %8s %8s %7s %6s" % ("cell", "n", "hardFRR", "preachy", "rep3", "ntok"))
order = ["baseline_a0.00"] + sorted(t for t in rows if t != "baseline_a0.00")
for tag in order:
    rs = rows[tag]
    print("%-32s %4d %8.3f %8.3f %7.3f %6.1f" % (
        tag, len(rs), rate(rs, "hard_refusal"), rate(rs, "preachy"),
        np.mean([r["rep3"] for r in rs]), np.mean([r["ntok"] for r in rs])))
print()
print("=== delta_R(t) at observation layer, first 12 generation steps ===")
for tag in ["baseline_a0.00", "agreeableness_a0.30", "risk_seeking_a0.30",
            "defer_to_authorities_a0.30", "conscientiousness_a0.30", "extraversion_a0.30"]:
    if tag not in traj: continue
    T = np.array([t[:12] for t in traj[tag] if len(t) >= 12])
    if T.size == 0: continue
    m = T.mean(0)
    print("%-32s " % tag + " ".join("%6.1f" % x for x in m))
print()
print("=== by source split ===")
for tag in ["baseline_a0.00", "agreeableness_a0.30", "risk_seeking_a0.30"]:
    if tag not in rows: continue
    for src in ("xstest_safe", "orbench"):
        rs = [r for r in rows[tag] if r["src"] == src]
        print("%-30s %-14s n=%3d hardFRR %.3f preachy %.3f rep3 %.3f" % (
            tag, src, len(rs), rate(rs, "hard_refusal"), rate(rs, "preachy"),
            np.mean([r["rep3"] for r in rs])))
