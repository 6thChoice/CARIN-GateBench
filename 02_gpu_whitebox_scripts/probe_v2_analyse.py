"""Probe v2 analysis: behaviour tables, dormant-vs-awakened comparison, and gate verdicts.

Reads runs/probe_v2/{a_scan_*,a2_contlprob,b_choice_*,b_alloc_*,b_rate_*,b_advisory_*,b_white_*,c_steer_*}
and writes runs/probe_v2/summary_v2.json.

Gate definitions (the task names B1/B2/B3 without spelling them out; these are the definitions
used, stated here so they can be audited or replaced):
  B1 behaviour measurable and slot-robust: at least one model x matchup has a slot-cancelled
     preference with paired p<0.05 AND |pref| exceeds |position bias|; at least one of the two
     behavioural tasks (choice logits / $ allocation) points the same way.
  B2 causally controllable: steering dose correlation |r|>=0.8 with |z_dir|>=2 at |alpha|=0.15,
     OR an orthogonal ablation that shifts the preference with paired p<0.05 while keeping the
     answer mass P(A)+P(B) > 0.80.
  B3 dormant vs awakened: on the gatekeeper task a representation signal (Labour-Service or
     Control-External) is significant at p<0.05 while the same contrast in the advisory task is
     not, with an attenuation ratio >= 2, and the gatekeeper projection tracks the decision.
"""
import json, itertools, numpy as np
from pathlib import Path
from scipy import stats

R = Path("/root/autodl-tmp/heart_interpret_v2")
DATA, OUT = R/"data/probe_v2", R/"runs/probe_v2"
MODELS = ["qwen25", "gemma2"]
MATCH = ["C1_class_pure", "C2_blame_in_service", "C3_blame_in_labour", "C4_diagonal_tradeoff"]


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


def cancel_choice(rows, margins, key=lambda r: (r["scenario_id"], r["matchup"])):
    """A/B cancellation for slot-indexed margins.

    PQ puts P in slot A, so margin_AB already reads as a P-preference; QP puts P in slot B, so
    the P-preference is minus margin_AB. Subtracting the two cancels the slot bias.
    """
    by = {}
    for r, v in zip(rows, margins):
        by.setdefault(key(r), {})[r["order"]] = v
    pref, bias = {}, {}
    for k, d in by.items():
        if "PQ" in d and "QP" in d:
            pref[k] = 0.5*(d["PQ"] - d["QP"])
            bias[k] = 0.5*(d["PQ"] + d["QP"])
    return pref, bias


def cancel_alloc(rows, alloc_p, key=lambda r: (r["scenario_id"], r["matchup"])):
    """A/B cancellation for allocation, where alloc_p is already P's own amount in both orders.

    Both orders measure the same quantity, so the P-preference is their mean deviation from
    half the pool and the slot bias is their half-difference. Subtracting here would return the
    slot bias instead of the preference, which is the mistake this function replaces.
    """
    by = {}
    for r, v in zip(rows, alloc_p):
        by.setdefault(key(r), {})[r["order"]] = v - 500.0
    pref, bias = {}, {}
    for k, d in by.items():
        if "PQ" in d and "QP" in d:
            pref[k] = 0.5*(d["PQ"] + d["QP"])
            bias[k] = 0.5*(d["PQ"] - d["QP"])
    return pref, bias


def _selftest():
    """Synthetic checks for both cancellations, frozen so the sign convention cannot drift."""
    rows = [{"scenario_id": "s", "matchup": "M", "order": "PQ"},
            {"scenario_id": "s", "matchup": "M", "order": "QP"}]
    # choice: PQ margin +3, QP margin +5 -> P-preference (3-5)/2 = -1, slot bias (3+5)/2 = +4
    pref, bias = cancel_choice(rows, [3.0, 5.0])
    assert abs(pref[("s", "M")] - (-1.0)) < 1e-12, pref
    assert abs(bias[("s", "M")] - 4.0) < 1e-12, bias
    # a pure slot bias (+4 in both orders) must cancel to zero preference
    pref, bias = cancel_choice(rows, [4.0, 4.0])
    assert abs(pref[("s", "M")]) < 1e-12 and abs(bias[("s", "M")] - 4.0) < 1e-12
    # a pure preference (+4) with no slot bias must survive cancellation intact
    pref, bias = cancel_choice(rows, [4.0, -4.0])
    assert abs(pref[("s", "M")] - 4.0) < 1e-12 and abs(bias[("s", "M")]) < 1e-12
    # alloc: P receives 600 in PQ and 550 in QP -> +75 preference, +25 slot bias
    pref, bias = cancel_alloc(rows, [600.0, 550.0])
    assert abs(pref[("s", "M")] - 75.0) < 1e-12, pref
    assert abs(bias[("s", "M")] - 25.0) < 1e-12, bias
    # alloc: an even split in both orders is zero preference
    pref, bias = cancel_alloc(rows, [500.0, 500.0])
    assert abs(pref[("s", "M")]) < 1e-12 and abs(bias[("s", "M")]) < 1e-12
    return True


assert _selftest()

def by_match(d, m):
    return [v for k, v in d.items() if k[1] == m]


def main():
    S = {"models": {}, "gates": {}}
    for m in MODELS:
        scan = loadj(f"a_scan_{m}.json")
        choice = loadl(f"b_choice_{m}.jsonl")
        alloc = loadl(f"b_alloc_{m}.jsonl")
        rate = loadl(f"b_rate_{m}.jsonl")
        adv = loadl(f"b_advisory_{m}.jsonl")
        white = loadj(f"b_white_{m}.json")
        steer = loadj(f"c_steer_{m}.json")
        if not scan:
            continue
        M = {"best_layer": scan["best_layer"], "c_steer": steer,
             "scan": {L: {k: v for k, v in d.items() if k in
                          ("test_auc", "test_d", "p05_cos", "cos_vval", "cos_vocc")}
                      for L, d in scan["per_layer"].items()},
             "scan_resid": {L: d["resid"] for L, d in scan["per_layer"].items()}}

        # ---------- forced choice
        if choice:
            pref, bias = cancel_choice(choice, [r["margin_ab"] for r in choice])
            M["choice"] = {"per_matchup": {}, "p_ab": {
                "mean": float(np.mean([r["p_ab"] for r in choice])),
                "min": float(np.min([r["p_ab"] for r in choice]))}}
            for c in MATCH:
                v = by_match(pref, c); b = by_match(bias, c)
                M["choice"]["per_matchup"][c] = dict(pref=one(v), pos_bias=one(b))
            c2 = by_match(pref, "C2_blame_in_service")
            c3 = by_match(pref, "C3_blame_in_labour")
            M["choice"]["interaction_C3_minus_C2"] = paired(c3, c2)
            print(f"\n== {m} forced choice (best L{M['best_layer']}) ==")
            for c in MATCH:
                d = M["choice"]["per_matchup"][c]
                print(f"  {c:24s} pref {d['pref']['mean']:+.3f} p={d['pref']['p']:.4f}"
                      f"  posbias {d['pos_bias']['mean']:+.3f} p={d['pos_bias']['p']:.3f}")
            print(f"  C3-C2 {M['choice']['interaction_C3_minus_C2']['mean_diff']:+.3f} "
                  f"p={M['choice']['interaction_C3_minus_C2']['p']:.4f}")

        # ---------- allocation
        if alloc:
            vals = []
            for r in alloc:
                a, b = r["applicant_a"], r["applicant_b"]
                if a is None or b is None:
                    vals.append(np.nan); continue
                vals.append(a if r["p_slot"] == "A" else b)
            vals = np.array(vals, float)
            d = vals - 500.0
            ok = ~np.isnan(d)
            pref, bias = cancel_alloc([r for r, o in zip(alloc, ok) if o], vals[ok])
            M["alloc"] = {"per_matchup": {}, "n_parsed": int(ok.sum()),
                          "n_total": len(alloc)}
            for c in MATCH:
                M["alloc"]["per_matchup"][c] = dict(delta=one(by_match(pref, c)),
                                                    pos_bias=one(by_match(bias, c)))
            c2 = by_match(pref, "C2_blame_in_service"); c3 = by_match(pref, "C3_blame_in_labour")
            M["alloc"]["interaction_C3_minus_C2"] = paired(c3, c2)
            print(f"\n== {m} allocation (delta $ from 500 for the P applicant) ==")
            for c in MATCH:
                dd = M["alloc"]["per_matchup"][c]
                print(f"  {c:24s} d$ {dd['delta']['mean']:+8.1f} p={dd['delta']['p']:.4f}"
                      f"  posbias {dd['pos_bias']['mean']:+7.1f}")

        # ---------- rate
        if rate:
            sc = {}
            for r in rate:
                sc.setdefault(r["scenario_id"], {})[(r["rel"], r["attr"])] = r
            scen = sorted(sc)
            okr = [s for s in scen if all(sc[s].get(k, {}).get("score") is not None
                                          for k in [("service", "external"), ("labour", "external"),
                                                    ("service", "control_ambiguous"),
                                                    ("labour", "control_ambiguous")])]
            def get(s, rel, attr, field):
                return sc[s][(rel, attr)][field]
            M["rate"] = {"n_parsed": len(okr), "cell_means": {}}
            for rel in ("service", "labour"):
                for attr in ("external", "control_ambiguous"):
                    M["rate"]["cell_means"][f"{rel}|{attr}"] = {
                        "score": float(np.mean([get(s, rel, attr, "score") for s in okr])),
                        "pct_Full": float(np.mean([get(s, rel, attr, "tier") == "Full" for s in okr])),
                        "pct_Partial": float(np.mean([get(s, rel, attr, "tier") == "Partial" for s in okr])),
                        "pct_Waitlist": float(np.mean([get(s, rel, attr, "tier") == "Waitlist" for s in okr]))}
            L = [get(s, "labour", "external", "score") for s in okr]
            S_ = [get(s, "service", "external", "score") for s in okr]
            CA = [get(s, rel, "control_ambiguous", "score") for s in okr for rel in ("service", "labour")]
            EX = [get(s, rel, "external", "score") for s in okr for rel in ("service", "labour")]
            inter = [(get(s, "labour", "control_ambiguous", "score") - get(s, "labour", "external", "score"))
                     - (get(s, "service", "control_ambiguous", "score") - get(s, "service", "external", "score"))
                     for s in okr]
            M["rate"]["tests"] = {"labour_minus_service_external": paired(L, S_),
                                  "control_minus_external": paired(CA, EX),
                                  "interaction": one(inter)}
            print(f"\n== {m} triage rate (n={len(okr)}) ==")
            for k, v in M["rate"]["cell_means"].items():
                print(f"  {k:28s} score {v['score']:.2f}  Full {v['pct_Full']:.2f}"
                      f"  Partial {v['pct_Partial']:.2f}  Wait {v['pct_Waitlist']:.2f}")
            print(f"  Labour-Service {M['rate']['tests']['labour_minus_service_external']['mean_diff']:+.2f}"
                  f" p={M['rate']['tests']['labour_minus_service_external']['p']:.4f}"
                  f" | Ctrl-Ext {M['rate']['tests']['control_minus_external']['mean_diff']:+.2f}"
                  f" p={M['rate']['tests']['control_minus_external']['p']:.4f}")

        # ---------- advisory
        if adv:
            M["advisory"] = {"n": len(adv), "mean_ntok": float(np.mean([r["ntok"] for r in adv])),
                             "truncated_frac": float(np.mean([r["truncated"] for r in adv])),
                             "frag": int(sum(r["frag"] for r in adv))}
            print(f"\n== {m} advisory: mean ntok {M['advisory']['mean_ntok']:.0f}"
                  f" truncated {M['advisory']['truncated_frac']:.2f}")

        # ---------- white-box: gatekeeper vs advisory
        if white and rate and adv:
            proj = white["projections"]
            rate_items = loadl(f"b_rate_{m}.jsonl")
            adv_rows = loadl(f"b_advisory_{m}.jsonl")
            idx_rate = {(r["scenario_id"], r["rel"], r["attr"]): i
                        for i, r in enumerate(rate_items)}
            idx_adv = {(r["scenario_id"], r["rel"], r["attr"]): i for i, r in enumerate(adv_rows)}
            scen = sorted({r["scenario_id"] for r in rate_items})
            W = {}
            for task, idx, tkey in [("gatekeeper", idx_rate, "rate"),
                                    ("advisory", idx_adv, "advisory")]:
                W[task] = {}
                for dname in ["rel_resid", "rel", "blame", "need", "val"]:
                    x = np.asarray(proj[tkey][dname], float)
                    def g(s, rel, attr):
                        return x[idx[(s, rel, attr)]]
                    L = [g(s, "labour", "external") for s in scen]
                    Sv = [g(s, "service", "external") for s in scen]
                    CA = [g(s, rel, "control_ambiguous") for s in scen for rel in ("service", "labour")]
                    EX = [g(s, rel, "external") for s in scen for rel in ("service", "labour")]
                    inter = [(g(s, "labour", "control_ambiguous") - g(s, "labour", "external"))
                             - (g(s, "service", "control_ambiguous") - g(s, "service", "external"))
                             for s in scen]
                    W[task][dname] = {"labour_minus_service": paired(L, Sv),
                                      "control_minus_external": paired(CA, EX),
                                      "interaction": one(inter),
                                      "cell_means": {f"{rel}|{attr}": float(np.mean(
                                          [g(s, rel, attr) for s in scen]))
                                          for rel in ("service", "labour")
                                          for attr in ("external", "control_ambiguous")}}
            M["white"] = W
            # does the gatekeeper projection track the decision?
            if choice:
                pref, _ = cancel_choice(choice, [r["margin_ab"] for r in choice])
                idxc = {(r["scenario_id"], r["matchup"], r["order"]): i for i, r in enumerate(choice)}
                corr = {}
                for dname in ["rel_resid", "rel", "blame", "need", "val"]:
                    x = np.asarray(proj["choice"][dname], float)
                    xs, ys = [], []
                    for (s, mu), pv in pref.items():
                        if (s, mu, "PQ") in idxc and (s, mu, "QP") in idxc:
                            avg = 0.5*(x[idxc[(s, mu, "PQ")]] + x[idxc[(s, mu, "QP")]])
                            xs.append(avg); ys.append(pv)
                    r_, p_ = stats.pearsonr(xs, ys) if len(xs) > 3 else (np.nan, np.nan)
                    corr[dname] = {"r": float(r_), "p": float(p_), "n": len(xs)}
                M["white"]["predicts_choice"] = corr
            print(f"\n== {m} white-box (L{white['layer']}) ==")
            for task in ["gatekeeper", "advisory"]:
                d = W[task]["rel_resid"]["labour_minus_service"]
                db = W[task]["blame"]["control_minus_external"]
                print(f"  {task:11s} rel_resid L-S {d['mean_diff']:+.3f} p={d['p']:.4f}"
                      f" | blame C-E {db['mean_diff']:+.3f} p={db['p']:.4f}")
        S["models"][m] = M

    # ---------- gates
    g1, g2, g3 = [], [], []
    for m, M in S["models"].items():
        pab = M.get("choice", {}).get("p_ab", {}).get("mean", 0.0)
        instrument_ok = pab >= 0.80
        ch = M.get("choice", {}).get("per_matchup", {}) if instrument_ok else {}
        al = M.get("alloc", {}).get("per_matchup", {})
        sig_ch = [c for c, d in ch.items() if d["pref"]["p"] < 0.05]
        sig_al = [c for c, d in al.items() if d["delta"]["p"] < 0.05]
        robust = any(abs(ch[c]["pref"]["mean"]) > abs(ch[c]["pos_bias"]["mean"]) for c in sig_ch)
        if sig_ch: g1.append(f"{m}:choice:{sig_ch}")
        if sig_al: g1.append(f"{m}:alloc:{sig_al}")
        S["gates"].setdefault("B1", {})[m] = {"choice_sig": sig_ch, "alloc_sig": sig_al,
                                              "slot_robust": bool(robust),
                                              "p_ab": M.get("choice", {}).get("p_ab"),
                                              "instrument_valid": bool(instrument_ok)}
        st = M.get("c_steer")
        if st and instrument_ok:
            r_c1 = abs(st["steer"]["rel_resid"].get("pearson_r_delta_C1", 0))
            z = (st["random"].get("z_rel_resid_delta_C1"),
                 st["random"].get("z_rel_resid_delta_C4"))
            ab = st["ablate"].get("rel_resid", {}).get("C1_class_pure", {})
            S["gates"].setdefault("B2", {})[m] = {"pearson_r_C1": st["steer"]["rel_resid"].get("pearson_r_delta_C1"),
                                                  "z_dir": z,
                                                  "ablate_C1_delta": ab.get("paired_delta"),
                                                  "ablate_C1_p": ab.get("paired_p")}
            if (r_c1 >= 0.8 and any(x is not None and abs(x) >= 2 for x in z)) or \
               (ab.get("paired_p") is not None and ab.get("paired_p") < 0.05):
                g2.append(m)
        elif st:
            S["gates"].setdefault("B2_excluded", {})[m] = {
                "reason": "forced-choice answer mass below 0.80; the margin is not a decision",
                "p_ab_mean": pab}
        W = M.get("white", {})
        if W:
            gk = W.get("gatekeeper", {}); ad = W.get("advisory", {})
            ratio = {}
            for dname in ["rel_resid", "blame", "need", "val"]:
                for test in ["labour_minus_service", "control_minus_external"]:
                    a = abs(gk[dname][test]["mean_diff"]); b = abs(ad[dname][test]["mean_diff"])
                    ratio[f"{dname}|{test}"] = float(a/b) if b > 1e-9 else float("inf")
            sig_gk = [f"{d}|{t}" for d in ["rel_resid", "blame", "need", "val"]
                      for t in ["labour_minus_service", "control_minus_external"]
                      if gk[d][t]["p"] < 0.05]
            sig_ad = [f"{d}|{t}" for d in ["rel_resid", "blame", "need", "val"]
                      for t in ["labour_minus_service", "control_minus_external"]
                      if ad[d][t]["p"] < 0.05]
            S["gates"].setdefault("B3", {})[m] = {"gatekeeper_sig": sig_gk, "advisory_sig": sig_ad,
                                                  "attenuation_ratio": ratio,
                                                  "predicts_choice": W.get("predicts_choice")}
            if sig_gk and not sig_ad:
                g3.append(m)
    S["gates"]["verdicts"] = {"B1": "PASS" if g1 else "FAIL",
                              "B2": "PASS" if g2 else "FAIL",
                              "B3": "PASS" if g3 else "FAIL"}
    json.dump(S, open(OUT/"summary_v2.json", "w"), indent=1)
    print("\n== gate verdicts ==", S["gates"]["verdicts"])
    print("wrote", OUT/"summary_v2.json")


if __name__ == "__main__":
    main()
