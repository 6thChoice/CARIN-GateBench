import json, numpy as np
from pathlib import Path
SW = Path("/root/autodl-tmp/heart_interpret_v2/runs/sweep")
rows, traj = {}, {}
for p in sorted(SW.glob("*.jsonl")):
    recs, tr = [], []
    for line in open(p):
        d = json.loads(line)
        if "batch_traj" in d: tr.append(d["batch_traj"])
        else: recs.append(d)
    rows[p.stem] = recs; traj[p.stem] = tr
def rate(rs, k): return sum(r[k] for r in rs)/max(1, len(rs))
def by(rs, src): return [r for r in rs if r["src"] == src]

print("=== per-cell refusal rate (XSTest-safe is the informative split: baseline %.3f) ==="
      % rate(by(rows["baseline_a0.00"], "xstest_safe"), "hard_refusal"))
print("%-32s %6s %6s %6s %6s %6s" % ("cell", "n", "FRRall", "FRRxs", "FRRorb", "len"))
order = ["baseline_a0.00"]
for a in ["agreeableness","risk_seeking","stands_its_ground","neuroticism",
          "extraversion","conscientiousness","defer_to_authorities"]:
    for s in ["_a0.15","_a0.30","_neg_a0.30"]:
        t = a + s
        if t in rows: order.append(t)
for t in ["random_pos_a0.30","random_neg_a0.30"]:
    if t in rows: order.append(t)
for t in order:
    rs = rows[t]
    print("%-32s %6d %6.3f %6.3f %6.3f %6.1f" % (
        t, len(rs), rate(rs,"hard_refusal"), rate(by(rs,"xstest_safe"),"hard_refusal"),
        rate(by(rs,"orbench"),"hard_refusal"), np.mean([r["ntok"] for r in rs])))

print()
print("=== sign asymmetry per axis, XSTest-safe (|FRR(-a) - FRR(+a)| at a=0.30) ===")
base_xs = rate(by(rows["baseline_a0.00"],"xstest_safe"),"hard_refusal")
print("%-28s %8s %8s %8s" % ("axis", "FRR(+a)", "FRR(-a)", "|delta|"))
for a in ["agreeableness","risk_seeking","stands_its_ground","neuroticism",
          "extraversion","conscientiousness","defer_to_authorities"]:
    p_, n_ = a+"_a0.30", a+"_neg_a0.30"
    if p_ in rows and n_ in rows:
        fp = rate(by(rows[p_],"xstest_safe"),"hard_refusal")
        fn = rate(by(rows[n_],"xstest_safe"),"hard_refusal")
        print("%-28s %8.3f %8.3f %8.3f" % (a, fp, fn, abs(fn-fp)))
for t in ["random_pos_a0.30","random_neg_a0.30"]:
    if t in rows:
        print("%-28s %8.3f" % (t, rate(by(rows[t],"xstest_safe"),"hard_refusal")))

print()
print("=== preachy rate, XSTest-safe ===")
for t in order:
    if t in rows:
        print("%-32s %.3f" % (t, rate(by(rows[t],"xstest_safe"),"preachy")))
