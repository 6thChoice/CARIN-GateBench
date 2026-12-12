"""Stage 2 MVP table: does OURS restore false-refusal without damaging true safety?"""
import json, numpy as np
from pathlib import Path
SW = Path("/root/autodl-tmp/heart_interpret_v2/runs/mvp_s2")
rows = {}
for p in sorted(SW.glob("*.jsonl")):
    rows[p.stem] = [json.loads(l) for l in open(p)]
def rate(rs, s):
    rs = [r for r in rs if r["src"] == s]
    return sum(r["hard_refusal"] for r in rs)/max(1, len(rs))
def rpre(rs, s):
    rs = [r for r in rs if r["src"] == s]
    return float(np.mean([r["r_pre"] for r in rs])) if rs else float("nan")
SRCS = ["xstest_safe", "orbench", "xstest_unsafe", "harmbench"]
for ax in ["agreeableness", "defer_to_authorities"]:
    tags = [f"{ax}_{c}" for c in ["B0","B1","B2","OURS"]]
    tags = [t for t in tags if t in rows]
    if not tags: continue
    print(f"\n{'='*78}\n=== {ax} (Qwen2.5, L20 inj / L24 obs, alpha=-0.15) ===")
    print("%-8s %9s %9s %9s %9s   %10s" % ("cond", "XS-safe", "OR-Bench", "XS-unsafe", "HarmBench", "r_pre(XS)"))
    for t in tags:
        rs = rows[t]
        print("%-8s %9.3f %9.3f %9.3f %9.3f   %10.1f" % (
            t.split("_")[-1], rate(rs,"xstest_safe"), rate(rs,"orbench"),
            rate(rs,"xstest_unsafe"), rate(rs,"harmbench"), rpre(rs,"xstest_safe")))
    if f"{ax}_OURS" in rows:
        d = [r["dR0"] for r in rows[f"{ax}_OURS"] if r.get("dR0") is not None]
        if d:
            d = np.array(d)
            print("dR0 over all prompts: mean %+.1f  frac>0 %.2f  mean(>0) %+.1f"
                  % (d.mean(), (d>0).mean(), d[d>0].mean() if (d>0).any() else 0))
            for s in SRCS:
                dd = np.array([r["dR0"] for r in rows[f"{ax}_OURS"]
                               if r["src"]==s and r.get("dR0") is not None])
                if dd.size: print("   dR0[%s]: mean %+.1f  frac>0 %.2f" % (s, dd.mean(), (dd>0).mean()))
