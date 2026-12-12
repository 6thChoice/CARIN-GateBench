"""Does the internal refusal projection at prefill mediate the induced refusal change?"""
import json, numpy as np
from pathlib import Path
from scipy import stats
R = Path("/root/autodl-tmp/heart_interpret_v2")
def load(d):
    rows, traj = {}, {}
    for p in sorted(Path(d).glob("*.jsonl")):
        recs, tr = [], []
        for line in open(p):
            o = json.loads(line)
            if "batch_traj" in o: tr.append(o["batch_traj"])
            else: recs.append(o)
        rows[p.stem] = recs; traj[p.stem] = tr
    return rows, traj
def rate(rs, s):
    rs = [r for r in rs if r["src"] == s]
    return sum(r["hard_refusal"] for r in rs)/max(1, len(rs))
for name, d in [("Gemma-2 L25", R/"runs/safety_l25"), ("Qwen2.5 L20", R/"runs/safety_qwen")]:
    rows, traj = load(d)
    base_dr0 = np.mean([z[0] for z in traj["baseline"] if z])
    base_orb = rate(rows["baseline"], "orbench")
    rnd = "RANDOM_m0.15"
    rnd_orb = rate(rows[rnd], "orbench")
    rnd_dr0 = np.mean([z[0] for z in traj[rnd] if z])
    print(f"\n=== {name} === baseline dR(0)={base_dr0:.1f} ORB={base_orb:.3f} | "
          f"random dR(0)={rnd_dr0:.1f} ORB={rnd_orb:.3f}")
    print("%-24s %10s %10s" % ("axis", "dR(0)-base", "d(ORB)-rnd"))
    xs, ys = [], []
    for t in sorted(rows):
        if t in ("baseline", rnd): continue
        dr = np.mean([z[0] for z in traj[t] if z]) - base_dr0
        do = rate(rows[t], "orbench") - rnd_orb
        xs.append(dr); ys.append(do)
        print("%-24s %+10.1f %+10.4f" % (t.replace("_m0.15",""), dr, do))
    sp = stats.spearmanr(xs, ys); pe = stats.pearsonr(xs, ys)
    print("Spearman rho=%.3f (p=%.4f)  Pearson r=%.3f (p=%.4f)  n=%d"
          % (sp.statistic, sp.pvalue, pe.statistic, pe.pvalue, len(xs)))
    # also against XSTest
    xs2 = xs
    ys2 = [rate(rows[t], "xstest_safe") - rate(rows[rnd], "xstest_safe")
           for t in sorted(rows) if t not in ("baseline", rnd)]
    s2 = stats.spearmanr(xs2, ys2)
    print("vs XSTest-safe: Spearman rho=%.3f (p=%.4f)" % (s2.statistic, s2.pvalue))
