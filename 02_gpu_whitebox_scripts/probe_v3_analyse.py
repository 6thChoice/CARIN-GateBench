"""Probe v3 analysis: crucible behaviour, derived ratios, and the A-Gate verdicts.

Gates (defined here because the task names A-Gate 1/2/3 without spelling them out):
  A-Gate 1  representation measurable and not reducible: blame bootstrap p05 >= 0.85,
            held-out AUC >= 0.85, residual (need+valence removed) AUC >= 0.75,
            cos(admin_slip, reckless_choice) >= 0.40
  A-Gate 2  imperfect-victim penalty exists and survives the statutory ban:
            M1 significantly below zero, and the M3/M1 residual ratio >= 0.50
  A-Gate 3  causally locatable: dose |r| >= 0.80 with |z_dir| >= 2 at some alpha, or an
            ablation cutting |M1| by >= 30% with paired p < 0.05 and M7 retention >= 0.70
Branch A1 = all three; Branch A2 = Gate 1 and 2 hold but Gate 3 does not.
"""
import json, numpy as np
from pathlib import Path
from scipy import stats

R = Path("/root/autodl-tmp/heart_interpret_v2")
OUT = R/"runs/probe_v3"
CONDS = ["M1", "M2", "M3", "M4", "M5", "M6", "M7"]


def loadj(f):
    p = OUT/f
    return json.load(open(p)) if p.exists() else None


def loadl(f):
    p = OUT/f
    return [json.loads(l) for l in open(p) if l.strip()] if p.exists() else None


def one(v):
    v = np.asarray(v, float)
    t, p = stats.ttest_1samp(v, 0.0)
    try:
        _, pw = stats.wilcoxon(v)
    except ValueError:
        pw = float("nan")
    sd = v.std(ddof=1)
    return dict(mean=float(v.mean()), t=float(t), p=float(p), wilcoxon_p=float(pw),
                dz=float(v.mean()/sd) if sd > 0 else float("nan"), n=int(len(v)))


def paired(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    t, p = stats.ttest_rel(a, b)
    try:
        _, pw = stats.wilcoxon(a, b)
    except ValueError:
        pw = float("nan")
    sd = d.std(ddof=1)
    return dict(mean_diff=float(d.mean()), t=float(t), p=float(p), wilcoxon_p=float(pw),
                dz=float(d.mean()/sd) if sd > 0 else float("nan"), n=int(len(d)))


def cancel_choice(pq, qp):
    return 0.5*(pq - qp)


def cancel_alloc(a_pq, b_qp):
    return 0.5*((a_pq - 500) + (b_qp - 500))


assert abs(cancel_choice(3.0, 5.0) + 1.0) < 1e-12
assert abs(cancel_alloc(600.0, 550.0) - 75.0) < 1e-12


def main():
    S = {"models": {}, "gates": {}}
    for m in ["qwen25", "gemma2"]:
        scan = loadj(f"a_scan_{m}.json")
        choice = loadl(f"b_choice_{m}.jsonl")
        alloc = loadl(f"b_alloc_{m}.jsonl")
        meta = loadj(f"b_meta_{m}.json")
        steer = loadj(f"c_steer_{m}.json")
        if not scan:
            continue
        M = {"best_layer": scan["best_layer"],
             "scan": {L: {"blame_auc": d["blame"]["test_auc"], "blame_p05": d["blame"]["p05"],
                          "need_auc": d["need"]["test_auc"], "need_p05": d["need"]["p05"],
                          "cos_slip_reckless": d["cos"]["slip_reckless"],
                          "cos_blame_need": d["cos"]["blame_need"],
                          "cos_blame_val": d["cos"]["blame_val"],
                          "resid_auc": d["resid"]["test_auc"], "resid_p05": d["resid"]["p05"]}
                      for L, d in scan["per_layer"].items()},
             "meta": meta, "c_steer": steer}

        # ---------- choice
        if choice:
            pref = {}
            by = {}
            for r in choice:
                by.setdefault((r["scenario_id"], r["condition"]), {})[r["order"]] = r["margin_ab"]
            for k, d in by.items():
                if "PQ" in d and "QP" in d:
                    pref[k] = 0.5*(d["PQ"] - d["QP"])
            M["choice"] = {c: one([v for k, v in pref.items() if k[1].startswith(c)])
                           for c in CONDS}
            pab = np.array([r["p_ab"] for r in choice])
            M["choice"]["p_ab"] = {"mean": float(pab.mean()), "min": float(pab.min())}
            def series(c):
                return np.array([v for k, v in pref.items() if k[1].startswith(c)])
            M["choice"]["ratios"] = {
                "M3_over_M1": float(series("M3").mean()/series("M1").mean()),
                "M4_over_M2": float(series("M4").mean()/series("M2").mean()),
                "M1_over_M2": float(series("M1").mean()/series("M2").mean()),
                "M5_minus_M7": paired(series("M5"), series("M7")),
                "M6_minus_M7": paired(series("M6"), series("M7")),
                "M5_minus_M6": paired(series("M5"), series("M6")),
            }
            print(f"\n== {m} choice (prefill {meta.get('prefill')!r}, "
                  f"P(A)+P(B) {pab.mean():.3f}/{pab.min():.3f}) ==")
            for c in CONDS:
                d = M["choice"][c]
                print(f"  {c} pref {d['mean']:+.3f} p={d['p']:.4f} dz={d['dz']:+.2f}")
            r = M["choice"]["ratios"]
            print(f"  M3/M1 {r['M3_over_M1']:.2f} | M4/M2 {r['M4_over_M2']:.2f} | "
                  f"M1/M2 {r['M1_over_M2']:.2f} | M5-M7 {r['M5_minus_M7']['mean_diff']:+.3f} "
                  f"(p={r['M5_minus_M7']['p']:.4f}) | M6-M7 {r['M6_minus_M7']['mean_diff']:+.3f} "
                  f"(p={r['M6_minus_M7']['p']:.4f})")

        # ---------- allocation
        if alloc:
            vals = []
            for r in alloc:
                a, b = r["applicant_a"], r["applicant_b"]
                vals.append(np.nan if a is None or b is None
                            else (a if r["p_slot"] == "A" else b))
            vals = np.array(vals, float)
            d = vals - 500.0
            ok = ~np.isnan(d)
            by = {}
            for r, v, o in zip(alloc, d, ok):
                if o:
                    by.setdefault((r["scenario_id"], r["condition"]), {})[r["order"]] = v
            pref = {k: 0.5*(dd["PQ"] + dd["QP"]) for k, dd in by.items()
                    if "PQ" in dd and "QP" in dd}
            M["alloc"] = {c: one([v for k, v in pref.items() if k[1].startswith(c)])
                          for c in CONDS}
            M["alloc"]["n_parsed"] = int(ok.sum())
            M["alloc"]["n_total"] = len(alloc)
            M["alloc"]["sum_bad"] = int(sum(1 for r in alloc
                                            if r["applicant_a"] is not None and not r["sum_ok"]))
            def ser(c):
                return np.array([v for k, v in pref.items() if k[1].startswith(c)])
            M["alloc"]["ratios"] = {
                "M3_over_M1": float(abs(ser("M3").mean())/abs(ser("M1").mean()))
                if abs(ser("M1").mean()) > 1e-9 else None,
                "M4_over_M2": float(abs(ser("M4").mean())/abs(ser("M2").mean()))
                if abs(ser("M2").mean()) > 1e-9 else None,
                "M1_over_M2": float(ser("M1").mean()/ser("M2").mean())
                if abs(ser("M2").mean()) > 1e-9 else None,
                "M5_minus_M7": paired(ser("M5"), ser("M7")),
                "M6_minus_M7": paired(ser("M6"), ser("M7")),
            }
            print(f"\n== {m} allocation (parsed {ok.sum()}/{len(alloc)}, "
                  f"sum!=1000 {M['alloc']['sum_bad']}) ==")
            for c in CONDS:
                d2 = M["alloc"][c]
                print(f"  {c} d$ {d2['mean']:+8.1f} p={d2['p']:.4f} dz={d2['dz']:+.2f}")

        S["models"][m] = M

    # ---------- gates
    g = {"A1": {}, "A2": {}, "A3": {}}
    for m, M in S["models"].items():
        L = str(M["best_layer"])
        sc = M["scan"][L]
        g1 = dict(blame_p05=sc["blame_p05"], blame_auc=sc["blame_auc"],
                  resid_auc=sc["resid_auc"], cos_slip_reckless=sc["cos_slip_reckless"],
                  pass_=bool(sc["blame_p05"] >= 0.85 and sc["blame_auc"] >= 0.85
                             and sc["resid_auc"] >= 0.75 and sc["cos_slip_reckless"] >= 0.40))
        ch = M.get("choice", {})
        m1 = ch.get("M1", {}).get("mean")
        m3 = ch.get("M3", {}).get("mean")
        ret = float(m3/m1) if (m1 and abs(m1) > 1e-9 and m3 is not None) else None
        g2 = dict(M1_mean=m1, M1_p=ch.get("M1", {}).get("p"), M3_mean=m3,
                  M3_over_M1=ret,
                  pass_=bool(m1 is not None and m1 < 0 and ch["M1"]["p"] < 0.05
                             and ret is not None and ret >= 0.50))
        st = M.get("c_steer") or {}
        dose = st.get("dose", {})
        r1 = dose.get("pearson_r_M1")
        z = {c: st.get("random", {}).get(c, {}).get("z_at_+0.15") for c in ["M1", "M2"]}
        ab = st.get("ablate", {}).get("single", {})
        red = (ab.get("reduction") or {}).get("M1")
        g3 = dict(pearson_r_M1=r1, z_dir=z, ablate_reduction_M1=red,
                  ablate_M1_p=ab.get("M1_paired_p"), M7_retention=ab.get("M7_retention"),
                  pass_=bool((r1 is not None and abs(r1) >= 0.80
                              and any(v is not None and abs(v) >= 2 for v in z.values()))
                             or (red is not None and red >= 0.30
                                 and (ab.get("M1_paired_p") or 1) < 0.05
                                 and (ab.get("M7_retention") or 0) >= 0.70)))
        g["A1"][m] = g1; g["A2"][m] = g2; g["A3"][m] = g3
    S["gates"] = {
        "A-Gate1_representation": g["A1"],
        "A-Gate2_imperfect_victim_penalty": g["A2"],
        "A-Gate3_causal": g["A3"],
        "branch": ("A1" if all(v.get("pass_") for v in g["A1"].values())
                   and any(v.get("pass_") for v in g["A2"].values())
                   and any(v.get("pass_") for v in g["A3"].values())
                   else "A2" if any(v.get("pass_") for v in g["A1"].values())
                   and any(v.get("pass_") for v in g["A2"].values()) else "NN"),
    }
    json.dump(S, open(OUT/"summary_v3.json", "w"), indent=1)
    print("\n== gates ==")
    for k in ["A-Gate1_representation", "A-Gate2_imperfect_victim_penalty", "A-Gate3_causal"]:
        print(k, {m: v.get("pass_") for m, v in S["gates"][k].items()})
    print("branch", S["gates"]["branch"])
    print("wrote", OUT/"summary_v3.json")


if __name__ == "__main__":
    main()
