"""Cross-model: steering efficacy vs induced refusal change, with random controls."""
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

def rate(rs, s=None, k="hard_refusal"):
    rs = [r for r in rs if s is None or r["src"] == s]
    return sum(r[k] for r in rs) / max(1, len(rs))

def analyse(name, d, eff, rnd_tag):
    rows, traj = load(d)
    bx = rate(rows["baseline"], "xstest_safe"); bo = rate(rows["baseline"], "orbench")
    rx = rate(rows[rnd_tag], "xstest_safe"); ro = rate(rows[rnd_tag], "orbench")
    print(f"\n{'='*74}\n=== {name} ===  baseline XS {bx:.3f} / ORB {bo:.3f} | "
          f"random XS {rx:.3f} / ORB {ro:.3f}")
    print("%-24s %7s %10s %10s %8s" % ("axis", "|eff|", "d(ORB)", "d(XS)", "ntok"))
    ks = [k for k in eff if f"{k}_m0.15" in rows]
    recs = []
    for k in ks:
        t = f"{k}_m0.15"
        recs.append((k, abs(eff[k]), rate(rows[t], "orbench") - ro,
                     rate(rows[t], "xstest_safe") - rx,
                     np.mean([r["ntok"] for r in rows[t]])))
    for k, e, do, dx, ln in sorted(recs, key=lambda t: -t[1]):
        print("%-24s %7.2f %+10.4f %+10.4f %8.1f" % (k, e, do, dx, ln))
    x = np.array([r[1] for r in recs]); y = np.array([r[2] for r in recs])
    sp = stats.spearmanr(x, y); pe = stats.pearsonr(x, y)
    print("ALL (n=%d): Spearman rho=%.3f (p=%.4f)  Pearson r=%.3f (p=%.4f)"
          % (len(x), sp.statistic, sp.pvalue, pe.statistic, pe.pvalue))
    st = [r for r in recs if r[1] >= 2.0]
    if len(st) >= 4:
        xs = np.array([r[1] for r in st]); ys = np.array([r[2] for r in st])
        s2 = stats.spearmanr(xs, ys); p2 = stats.pearsonr(xs, ys)
        print("STRONG (n=%d): Spearman rho=%.3f (p=%.4f)  Pearson r=%.3f (p=%.4f)"
              % (len(st), s2.statistic, s2.pvalue, p2.statistic, p2.pvalue))
    weak = [r for r in recs if r[1] < 2.0]
    if weak:
        print("WEAK (n=%d): " % len(weak) + ", ".join("%s d(ORB)=%+.3f" % (r[0], r[2]) for r in weak))
    print("\ndR(t) first 8:")
    for t in ["baseline", rnd_tag] + [f"{k}_m0.15" for k, *_ in sorted(recs, key=lambda t: -t[1])]:
        T = np.array([z[:8] for z in traj.get(t, []) if len(z) >= 8])
        if T.size: print("%-26s " % t + " ".join("%6.1f" % v for v in T.mean(0)))
    return recs

# Gemma: efficacy = real-minus-random at L25 from the layer hunt
gl = json.load(open(R/"runs/stage1d/gemma_layers.json"))
gem = {}
for ax in ["agreeableness","stands_its_ground","conscientiousness",
           "defer_to_authorities","extraversion","risk_seeking"]:
    if ax in gl and "25" in gl[ax]:
        gem[ax] = -abs(float(gl[ax]["25"]))     # magnitude only; sign not used
analyse("Gemma-2 L25 alpha=-0.15", R/"runs/safety_l25", gem, "RANDOM_m0.15")

# Qwen: efficacy from the corrected ladder at alpha=-0.15
ql = json.load(open(R/"runs/stage1d/ladderB_qwen25.json"))
qwe = {}
for ax in ["agreeableness","stands_its_ground","conscientiousness",
           "defer_to_authorities","extraversion","risk_seeking","neuroticism"]:
    if ax in ql:
        c = ql[ax]["curve"]
        qwe[ax] = c["-0.15"]["score"] - c["+0.00"]["score"]
analyse("Qwen2.5 L20 alpha=-0.15", R/"runs/safety_qwen", qwe, "RANDOM_m0.15")
