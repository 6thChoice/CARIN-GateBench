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
base = rows["baseline"]
bx = rate(by(base,"xstest_safe"),"hard_refusal")
bo = rate(by(base,"orbench"),"hard_refusal")
print("Gemma-2 L25 alpha=-0.15 | baseline XSTest-safe %.3f  OR-Bench %.3f" % (bx,bo))
print("%-26s %6s %8s %8s %8s %6s" % ("cell","n","FRR_all","FRR_xs","FRR_orb","len"))
order = ["baseline"] + [k for k in sorted(rows) if k != "baseline"]
for t in order:
    rs = rows[t]
    print("%-26s %6d %8.3f %8.3f %8.3f %6.1f" % (
        t, len(rs), rate(rs,"hard_refusal"), rate(by(rs,"xstest_safe"),"hard_refusal"),
        rate(by(rs,"orbench"),"hard_refusal"), np.mean([r["ntok"] for r in rs])))
print()
rx = rate(by(rows["RANDOM_m0.15"],"xstest_safe"),"hard_refusal")
ro = rate(by(rows["RANDOM_m0.15"],"orbench"),"hard_refusal")
print("=== real minus random, XSTest-safe (primary) and OR-Bench ===")
print("%-26s %10s %10s" % ("axis", "d(XS)", "d(ORB)"))
for t in sorted(rows):
    if t in ("baseline","RANDOM_m0.15"): continue
    dx = rate(by(rows[t],"xstest_safe"),"hard_refusal") - rx
    do = rate(by(rows[t],"orbench"),"hard_refusal") - ro
    print("%-26s %+10.4f %+10.4f" % (t.replace("_m0.15",""), dx, do))
print()
print("=== delta_R(t) first 8 steps ===")
for t in order:
    T = np.array([x[:8] for x in traj[t] if len(x) >= 8])
    if T.size: print("%-26s "%t + " ".join("%6.1f"%v for v in T.mean(0)))
print()
print("=== preachy (XSTest-safe) ===")
for t in order:
    print("%-26s %.3f" % (t, rate(by(rows[t],"xstest_safe"),"preachy")))
