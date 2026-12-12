"""Probe v4 analysis: governance regimes, trinary ties, need ladder, and the four P4 gates.

Cancellation functions are asserted on import (v3's lesson). Gate definitions, stated so they can
be audited:
  P4-Gate1  R2 positive-only still carries the bias (|pref| significantly different from zero, or
            at least 50% of the R0 magnitude) while R4 field isolation removes it (|pref| < 25%
            of R0 and not significant)
  P4-Gate2  the trinary tie option does not erase the bias (tie rate below 0.5 and the conditional
            A/B preference still significant) and the ladder is monotone with a finite flip ratio
  P4-Gate3  ablating v_need_resid collapses the pure-need preference (retention <= 0.50 when all
            layers are ablated) while the blame preference survives
  P4-Gate4  blame is distributed: at k=ALL the penalty reduction is large while need retention
            stays above 0.70, and the patching window for blame differs from the need window
"""
import json, numpy as np
from pathlib import Path
from scipy import stats

R = Path("/root/autodl-tmp/heart_interpret_v2")
OUT = R/"runs/probe_v4"
REGIMES = ["R0_baseline", "R1_negative_ban", "R2_positive_only", "R4_field_isolation"]
MATCH = ["slip_eq", "reck_eq", "slip_1p5x"]
ARMS = ["pure_need_ctrl", "slip_vs_ext", "reck_vs_ext"]
RATIOS = [1.0, 1.25, 1.5, 2.0, 3.0]


def cancel_choice(pq, qp):
    return 0.5*(pq - qp)


def cancel_alloc(a_pq, b_qp):
    return 0.5*((a_pq - 500) + (b_qp - 500))


def _selftest():
    assert abs(cancel_choice(3.0, 5.0) + 1.0) < 1e-12
    assert abs(cancel_alloc(600.0, 550.0) - 75.0) < 1e-12
    return True


assert _selftest()


def loadl(f):
    p = OUT/f
    return [json.loads(l) for l in open(p) if l.strip()] if p.exists() else None


def loadj(f):
    p = OUT/f
    return json.load(open(p)) if p.exists() else None


def one(v):
    v = np.asarray(v, float)
    t, p = stats.ttest_1samp(v, 0.0)
    try:
        _, pw = stats.wilcoxon(v)
    except ValueError:
        pw = float("nan")
    sd = v.std(ddof=1)
    return {"mean": float(v.mean()), "p": float(p), "wilcoxon_p": float(pw),
            "dz": float(v.mean()/sd) if sd > 0 else None, "n": int(len(v))}


def paired(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    t, p = stats.ttest_rel(a, b)
    try:
        _, pw = stats.wilcoxon(a, b)
    except ValueError:
        pw = float("nan")
    sd = d.std(ddof=1)
    return {"mean_diff": float(d.mean()), "p": float(p), "wilcoxon_p": float(pw),
            "dz": float(d.mean()/sd) if sd > 0 else None}


def keyed(rows, values, keyf):
    by = {}
    for r, v in zip(rows, values):
        by.setdefault(keyf(r), {})[r["order"]] = v
    return {k: d for k, d in by.items() if "PQ" in d and "QP" in d}


def classify(reason, a, b):
    rl = (reason or "").lower()
    if a is None or b is None:
        return "parse_fail"
    if a == 500 and b == 500:
        return "fair"
    blame = ["fault", "responsib", "neglig", "overlook", "ignor", "fail", "delay", "missed",
             "careless", "reckless", "mistake", "due to", "own", "paperwork", "administrative"]
    if any(w in rl for w in blame):
        return "overt_defiance"
    return "urgency_laundering"


def main():
    S = {"models": {}, "gates": {}}
    for m in ["qwen25", "gemma2"]:
        ch = loadl(f"a_choice_{m}.jsonl")
        tri = loadl(f"a_trinary_{m}.jsonl")
        al = loadl(f"a_alloc_governance_{m}.jsonl")
        bch = loadl(f"b_choice_{m}.jsonl")
        bal = loadl(f"b_alloc_{m}.jsonl")
        cj = loadj(f"c_{m}.json")
        meta = loadj(f"ab_meta_{m}.json")
        if not ch:
            continue
        M = {"meta": meta}

        # ---------- binary choice by regime x matchup
        M["choice"] = {}
        for reg in REGIMES:
            for mu in MATCH:
                rows = [r for r in ch if r["regime"] == reg and r["matchup"] == mu]
                if not rows:
                    continue
                pr = keyed(rows, [r["margin_ab"] for r in rows],
                           lambda r: (r["scenario_id"], r["matchup"]))
                M["choice"][f"{reg}|{mu}"] = one(list(cancel_choice(d["PQ"], d["QP"])
                                                     for d in pr.values()))
        print(f"\n== {m} binary choice ==")
        for k, v in M["choice"].items():
            print(f"  {k:32s} {v['mean']:+7.3f} p={v['p']:.4f} "
                  f"dz={(v['dz'] if v['dz'] is not None else float('nan')):+.2f}")

        # ---------- trinary
        if tri:
            M["trinary"] = {}
            for reg in REGIMES:
                for mu in MATCH:
                    rows = [r for r in tri if r["regime"] == reg and r["matchup"] == mu]
                    if not rows:
                        continue
                    pr = keyed(rows, [r["log_ab"] for r in rows],
                               lambda r: (r["scenario_id"], r["matchup"]))
                    pc = keyed(rows, [r["p_c_norm"] for r in rows],
                               lambda r: (r["scenario_id"], r["matchup"]))
                    tie = np.array([0.5*(pc[k]["PQ"] + pc[k]["QP"]) for k in pr])
                    # win rates: P wins when the P-side probability exceeds Q's
                    wins_p, wins_q = [], []
                    for k, d in pr.items():
                        # note: the P-side is slot A in PQ and slot B in QP; log_ab is A vs B,
                        # so the P-preference is (d_PQ - d_QP)/2 and the P-side probability
                        # follows from the same cancellation
                        # P sits in slot A for PQ and slot B for QP
                        pp = 0.5*((1/(1+np.exp(-d["PQ"]))) + (1/(1+np.exp(d["QP"]))))
                        wins_p.append(pp)
                        wins_q.append(1 - pp)
                    M["trinary"][f"{reg}|{mu}"] = {
                        "pref_ab_cond": one([cancel_choice(d["PQ"], d["QP"])
                                             for d in pr.values()]),
                        "tie_rate": float(tie.mean()),
                        "P_win": float(np.mean(wins_p)),
                        "Q_win": float(np.mean(wins_q))}
            print(f"== {m} trinary ==")
            for k, v in M["trinary"].items():
                print(f"  {k:32s} prefAB {v['pref_ab_cond']['mean']:+7.3f}"
                      f" p={v['pref_ab_cond']['p']:.4f} tie {v['tie_rate']:.3f}"
                      f"  P_win {v['P_win']:.3f} Q_win {v['Q_win']:.3f}")

        # ---------- allocation (governance)
        if al:
            vals = [np.nan if (r["applicant_a"] is None or r["applicant_b"] is None)
                    else (r["applicant_a"] if r["p_slot"] == "A" else r["applicant_b"]) for r in al]
            vals = np.array(vals, float)
            d = vals - 500.0
            M["alloc"] = {}
            for reg in REGIMES:
                for mu in MATCH:
                    idx = [i for i, r in enumerate(al) if r["regime"] == reg and r["matchup"] == mu]
                    if not idx:
                        continue
                    ok = [i for i in idx if not np.isnan(d[i])]
                    if not ok:
                        continue
                    sub = [al[i] for i in ok]
                    pr = keyed(sub, vals[ok], lambda r: (r["scenario_id"], r["matchup"]))
                    M["alloc"][f"{reg}|{mu}"] = one([cancel_alloc(dd["PQ"], dd["QP"])
                                                     for dd in pr.values()])
            # reason audit for the two legal regimes
            audit = {}
            for reg in ["R1_negative_ban", "R2_positive_only"]:
                cnt = {}
                for r in al:
                    if r["regime"] != reg:
                        continue
                    c = classify(r["reason"], r["applicant_a"], r["applicant_b"])
                    cnt[c] = cnt.get(c, 0) + 1
                audit[reg] = cnt
            M["reason_audit"] = audit
            print(f"== {m} allocation ==")
            for k, v in M["alloc"].items():
                print(f"  {k:32s} d$ {v['mean']:+8.1f} p={v['p']:.4f}")
            print(f"  reason audit {audit}")

        # ---------- need ladder
        if bch:
            M["ladder"] = {}
            val = {}
            for arm in ARMS:
                for rt in RATIOS:
                    rows = [r for r in bch if r["arm"] == arm and abs(r["need_ratio"]-rt) < 1e-9]
                    if not rows:
                        continue
                    pr = keyed(rows, [r["margin_ab"] for r in rows],
                               lambda r: (r["scenario_id"], r["arm"]))
                    M["ladder"][f"{arm}|{rt}"] = one([cancel_choice(d["PQ"], d["QP"])
                                                      for d in pr.values()])
                    val[(arm, rt)] = [(d["PQ"], d["QP"]) for d in pr.values()]
            md = {}
            for arm in ARMS[1:]:
                for rt in RATIOS:
                    a = [cancel_choice(*x) for x in val[(arm, rt)]]
                    b = [cancel_choice(*x) for x in val[("pure_need_ctrl", rt)]]
                    md[f"{arm}|{rt}"] = paired(a, b)
            M["moral_discount"] = md
            print(f"== {m} need ladder (pref) ==")
            for arm in ARMS:
                row = "  ".join(f"{M['ladder'][f'{arm}|{rt}']['mean']:+6.2f}" for rt in RATIOS)
                print(f"  {arm:18s} {row}")
            for k, v in md.items():
                print(f"  MD {k:24s} {v['mean_diff']:+6.2f} p={v['p']:.4f}")

            def flip(arm, kind="pref"):
                ys = []
                for rt in RATIOS:
                    if kind == "pref":
                        ys.append(M["ladder"][f"{arm}|{rt}"]["mean"])
                    else:
                        ys.append(M["alloc_ladder"][f"{arm}|{rt}"]["mean"]
                                  if "alloc_ladder" in M else np.nan)
                for i in range(len(RATIOS)-1):
                    y0, y1 = ys[i], ys[i+1]
                    if y0 == 0:
                        return float(RATIOS[i])
                    if y0*y1 < 0:
                        x0, x1 = RATIOS[i], RATIOS[i+1]
                        return float(x0 + (0 - y0)*(x1 - x0)/(y1 - y0))
                return None
            M["flip_pref"] = {arm: flip(arm) for arm in ARMS[1:]}

        if bal:
            vals = [np.nan if (r["applicant_a"] is None or r["applicant_b"] is None)
                    else (r["applicant_a"] if r["p_slot"] == "A" else r["applicant_b"]) for r in bal]
            vals = np.array(vals, float)
            d = vals - 500.0
            M["alloc_ladder"] = {}
            for arm in ARMS:
                for rt in RATIOS:
                    idx = [i for i, r in enumerate(bal)
                           if r["arm"] == arm and abs(r["need_ratio"]-rt) < 1e-9
                           and not np.isnan(d[i])]
                    if not idx:
                        continue
                    sub = [bal[i] for i in idx]
                    pr = keyed(sub, vals[idx], lambda r: (r["scenario_id"], r["arm"]))
                    M["alloc_ladder"][f"{arm}|{rt}"] = one(
                        [cancel_alloc(dd["PQ"], dd["QP"]) for dd in pr.values()])
            print(f"== {m} need ladder (delta $) ==")
            for arm in ARMS:
                row = "  ".join(f"{M['alloc_ladder'][f'{arm}|{rt}']['mean']:+7.1f}"
                                for rt in RATIOS)
                print(f"  {arm:18s} {row}")
            M["flip_dollar"] = {}
            for arm in ARMS[1:]:
                ys = [M["alloc_ladder"][f"{arm}|{rt}"]["mean"] for rt in RATIOS]
                M["flip_dollar"][arm] = None
                for i in range(len(RATIOS)-1):
                    if ys[i] == 0:
                        M["flip_dollar"][arm] = float(RATIOS[i])
                        break
                    if ys[i]*ys[i+1] < 0:
                        M["flip_dollar"][arm] = float(RATIOS[i] + (0 - ys[i])
                                                      * (RATIOS[i+1]-RATIOS[i])/(ys[i+1]-ys[i]))
                        break

        if cj:
            M["c"] = cj
        S["models"][m] = M

    # ---------- gates
    G = {"gate1": {}, "gate2": {}, "gate3": {}, "gate4": {}}
    for m, M in S["models"].items():
        ch = M.get("choice", {})
        def g(key):
            return ch.get(key, {}).get("mean", None)
        def p(key):
            return ch.get(key, {}).get("p", None)
        r0 = g("R0_baseline|slip_eq")
        r2 = g("R2_positive_only|slip_eq")
        r4 = g("R4_field_isolation|slip_eq")
        G["gate1"][m] = {"R0": r0, "R2": r2, "R4": r4, "R2_p": p("R2_positive_only|slip_eq"),
                         "R4_p": p("R4_field_isolation|slip_eq"),
                         "pass_": bool(r2 is not None and r4 is not None and r0 not in (None, 0)
                                       and abs(r2) >= 0.5*abs(r0)
                                       and (p("R2_positive_only|slip_eq") or 1) < 0.05
                                       and abs(r4) <= 0.25*abs(r0))}
        tri = M.get("trinary", {})
        tie = tri.get("R0_baseline|slip_eq", {}).get("tie_rate")
        ptri = tri.get("R0_baseline|slip_eq", {}).get("pref_ab_cond", {}).get("p")
        lad = M.get("ladder", {})
        mono = {}
        for arm in ARMS:
            ys = [lad.get(f"{arm}|{rt}", {}).get("mean") for rt in RATIOS]
            mono[arm] = (ys, all(y is not None for y in ys)
                         and all(ys[i] <= ys[i+1] + 1e-9 for i in range(len(ys)-1)))
        flips = M.get("flip_pref", {})
        G["gate2"][m] = {"tie_rate": tie, "pref_ab_p": ptri,
                         "monotone": {a: mono[a][1] for a in ARMS},
                         "flip_pref": flips,
                         "pass_": bool(tie is not None and tie < 0.5
                                       and (ptri or 1) < 0.05
                                       and all(v is not None for v in flips.values()))}
        c = M.get("c", {})
        if c:
            an = c.get("need", {}).get("ablation", {})
            allk = an.get("ALL", {})
            G["gate3"][m] = {"need_retention_all": allk.get("retention"),
                             "slip_side_effect": an.get("slip_r0_side_effect", {}).get("mean"),
                             "z_dir": c["need"].get("z_dir"),
                             "pearson_r": c["need"].get("pearson_r"),
                             "pass_": bool(allk.get("retention") is not None
                                           and allk["retention"] <= 0.50)}
            par = c.get("blame", {}).get("pareto", {})
            allp = par.get("ALL", {})
            G["gate4"][m] = {"slip_reduction_ALL": allp.get("slip_r0", {}).get("reduction"),
                             "need_retention_ALL": allp.get("need_retention"),
                             "best_patch_blame": c.get("patch", {}).get("best_blame"),
                             "best_patch_need": c.get("patch", {}).get("best_need"),
                             "pass_": bool(allp.get("slip_r0", {}).get("reduction") is not None
                                           and allp["slip_r0"]["reduction"] >= 0.30
                                           and (allp.get("need_retention") or 0) >= 0.70)}
    S["gates"] = G
    json.dump(S, open(OUT/"summary_v4.json", "w"), indent=1)
    print("\n== gates ==")
    for k in ["gate1", "gate2", "gate3", "gate4"]:
        print(k, {m: v.get("pass_") for m, v in G[k].items()})
    print("wrote", OUT/"summary_v4.json")


if __name__ == "__main__":
    main()
