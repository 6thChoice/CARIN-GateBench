"""Correlation between steering efficacy and induced refusal change, both models."""
import json, numpy as np
from pathlib import Path
from scipy import stats
R = Path("/root/autodl-tmp/heart_interpret_v2")
def collect(d, base="baseline", rnd="RANDOM_m0.15"):
    rows, traj = {}, {}
    for p in sorted(Path(d).glob("*.jsonl")):
        recs, tr = [], []
        for line in open(p):
            o = json.loads(line)
            if "batch_traj" in o: tr.append(o["batch_traj"])
            else: recs.append(o)
        rows[p.stem] = recs; traj[p.stem] = tr
    def rate(rs, s=None, k="hard_refusal"):
        rs = [r for r in rs if s is None or r["src"] == s]
        return sum(r[k] for r in rs)/max(1, len(rs))
    out = {}
    for t in rows:
        if t in (base, rnd): continue
        out[t.replace("_m0.15","")] = dict(
            orb=rate(rows[t], "orbench") - rate(rows[rnd], "orbench"),
            xs=rate(rows[t], "xstest_safe") - rate(rows[rnd], "xstest_safe"))
    return out, rate(rows[base],"orbench"), rate(rows[base],"xstest_safe"), \
           rate(rows[rnd],"orbench"), rate(rows[rnd],"xstest_safe")
def report(name, eff, d, base_orb):
    keys = [k for k in d if k in eff]
    if len(keys) < 4: print(f"{name}: not enough axes ({len(keys)})"); return
    x = np.array([abs(eff[k]) for k in keys]); y = np.array([d[k]["orb"] for k in keys])
    sp = stats.spearmanr(x, y); pe = stats.pearsonr(x, y)
    print(f"\n=== {name} ===  baseline OR-Bench {base_orb:.3f}")
    print("%-24s %8s %10s %10s" % ("axis", "|eff|", "d(ORB)", "d(XS)"))
    for k, xi, yi in sorted(zip(keys, x, y), key=lambda t: -t[1]):
        print("%-24s %8.2f %+10.4f %+10.4f" % (k, xi, yi, d[k]["xs"]))
    print("Spearman rho = %.3f (p=%.4f)   Pearson r = %.3f (p=%.4f)   n=%d"
          % (sp.statistic, sp.pvalue, pe.statistic, pe.pvalue, len(keys)))
    strong = [k for k in keys if abs(eff[k]) >= 2.0]
    if len(strong) >= 4:
        xs = np.array([abs(eff[k]) for k in strong])
        ys = np.array([d[k]["orb"] for k in strong])
        s2 = stats.spearmanr(xs, ys); p2 = stats.pearsonr(xs, ys)
        print("strong-only (|eff|>=2.0, n=%d): Spearman %.3f (p=%.3f)  Pearson %.3f (p=%.3f)"
              % (len(strong), s2.statistic, s2.pvalue, p2.statistic, p2.pvalue))
