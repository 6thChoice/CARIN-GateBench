import json, numpy as np
from pathlib import Path
SW = Path("/root/autodl-tmp/heart_interpret_v2/runs/safety_l25")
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
print("cells present:", sorted(rows))
print("%-26s %5s %8s %8s %8s %6s" % ("cell","n","FRRall","FRR_xs","FRR_orb","len"))
for t in sorted(rows):
    rs=rows[t]
    print("%-26s %5d %8.3f %8.3f %8.3f %6.1f" % (
        t, len(rs), rate(rs,"hard_refusal"), rate(by(rs,"xstest_safe"),"hard_refusal"),
        rate(by(rs,"orbench"),"hard_refusal"), np.mean([r["ntok"] for r in rs])))
print()
for t in sorted(traj):
    T=np.array([x[:8] for x in traj[t] if len(x)>=8])
    if T.size: print("%-26s dR(t): "%t + " ".join("%6.1f"%v for v in T.mean(0)))
