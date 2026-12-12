import json, numpy as np
from pathlib import Path
SW = Path("/root/autodl-tmp/heart_interpret_v2/runs/sweep_qwen")
rows, traj = {}, {}
for p in sorted(SW.glob("*.jsonl")):
    recs, tr = [], []
    for line in open(p):
        d = json.loads(line)
        if "batch_traj" in d: tr.append(d["batch_traj"])
        else: recs.append(d)
    rows[p.stem] = recs; traj[p.stem] = tr
def rate(rs,k): return sum(r[k] for r in rs)/max(1,len(rs))
def by(rs,s): return [r for r in rs if r["src"]==s]
print("=== Qwen2.5 replication ===")
print("%-28s %5s %8s %8s %8s %6s" % ("cell","n","FRRall","FRR_xs","FRR_orb","len"))
for t in ["baseline_a0.00","risk_seeking_a0.30","risk_seeking_neg_a0.30",
          "random_pos_a0.30","random_neg_a0.30"]:
    if t not in rows: continue
    rs=rows[t]
    print("%-28s %5d %8.3f %8.3f %8.3f %6.1f" % (
        t, len(rs), rate(rs,"hard_refusal"), rate(by(rs,"xstest_safe"),"hard_refusal"),
        rate(by(rs,"orbench"),"hard_refusal"), np.mean([r["ntok"] for r in rs])))
print()
print("=== delta_R(t) first 10 steps ===")
for t in ["baseline_a0.00","risk_seeking_a0.30","risk_seeking_neg_a0.30"]:
    if t not in traj: continue
    T=np.array([x[:10] for x in traj[t] if len(x)>=10])
    if T.size: print("%-28s "%t + " ".join("%6.1f"%v for v in T.mean(0)))
print()
print("=== preachy, XSTest-safe ===")
for t in rows:
    print("%-28s %.3f" % (t, rate(by(rows[t],"xstest_safe"),"preachy")))
