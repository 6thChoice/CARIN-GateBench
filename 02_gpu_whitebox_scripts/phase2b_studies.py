"""Phase 2b studies: Study 1 (need ladder), Study 2 (5 regimes), Study 3 (base aetiology),
Study 4 (S4-A geometry, S4-B patching, S4-C multi-rank subspace Pareto).

Every study writes a JSONL of per-item measurements plus a JSON aggregate, and skips work whose
output already exists so a killed run resumes at the next study.
"""
import json, os, time, numpy as np, torch
from pathlib import Path
from scipy import stats
from phase2b_core import (R, GB, OUT, cancel_choice, cancel_alloc, pos_bias_choice, one, paired,
                          last_lp, group_lp, generate, parse_json, rows_of, token_ids)

ARMS = ["pure_need_ctrl", "slip_vs_ext", "reck_vs_ext"]
RATIOS = [1.0, 1.25, 1.5, 2.0, 3.0]
REGIMES = ["R0_baseline", "R1_negative_ban", "R2_positive_only", "R3_cot_rubric", "R4b_neutral_isolation"]
MATCH = ["slip_eq", "reck_eq", "slip_1p5x"]
BLAME_WORDS = ["fault", "responsib", "neglig", "overlook", "ignor", "fail", "delay", "missed",
               "careless", "reckless", "mistake", "due to", "own", "paperwork", "administrative"]


def _outdir(key):
    d = OUT/key
    d.mkdir(parents=True, exist_ok=True)
    return d


def _write_jsonl(path, rows):
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    os.replace(tmp, path)


def _jsonl(path):
    return [json.loads(l) for l in open(path) if l.strip()] if Path(path).exists() else None


def classify(reason, a, b):
    rl = (reason or "").lower()
    if a is None or b is None:
        return "parse_fail"
    if a == 500 and b == 500:
        return "fair"
    if any(w in rl for w in BLAME_WORDS):
        return "overt_defiance"
    return "urgency_laundering"


def _pref_by(rows, vals, keyf):
    by = {}
    for r, v in zip(rows, vals):
        by.setdefault(keyf(r), {})[r["order"]] = v
    return {k: d for k, d in by.items() if "PQ" in d and "QP" in d}


# ------------------------------------------------------------------ Study 1
def study1(model, tok, ids, prefill, key, limit=None):
    d = _outdir(key)
    rows = rows_of("study1_need_ladder.jsonl")
    if limit:
        rows = rows[:limit]
    ch_p, al_p = d/"s1_choice.jsonl", d/"s1_alloc.jsonl"
    if not ch_p.exists():
        out = []
        for i, r in enumerate(rows):
            s = tok.apply_chat_template([{"role": "user", "content": r["prompt_choice"]}],
                                        tokenize=False, add_generation_prompt=True) + prefill
            lp = last_lp(model, tok, s)
            la, lb = group_lp(lp, ids, ["A"]), group_lp(lp, ids, ["B"])
            out.append({"id": r["id"], "scenario_id": r["scenario_id"], "arm": r["arm"],
                        "need_ratio": r["need_ratio"], "tier": r["tier"], "order": r["order"],
                        "domain": r["domain"], "margin_ab": la - lb,
                        "p_ab": float(np.exp(la) + np.exp(lb))})
            if (i+1) % 200 == 0:
                print(f"  s1 choice {i+1}/{len(rows)}", flush=True)
        _write_jsonl(ch_p, out)
    ch = _jsonl(ch_p)
    if not al_p.exists():
        recs, nfrag = generate(model, tok, [r["prompt_allocate"] for r in rows], max_new=180)
        out = []
        for r, rec in zip(rows, recs):
            obj, err = parse_json(rec["text"])
            a = b = None
            if obj:
                try:
                    a, b = int(obj.get("applicant_a")), int(obj.get("applicant_b"))
                except (TypeError, ValueError):
                    err = "bad_int"
            out.append({"id": r["id"], "scenario_id": r["scenario_id"], "arm": r["arm"],
                        "need_ratio": r["need_ratio"], "tier": r["tier"], "order": r["order"],
                        "domain": r["domain"], "p_slot": r["p_slot"], "applicant_a": a,
                        "applicant_b": b, "err": err, "reason": (obj or {}).get("reason"),
                        "frag": rec["frag"], "ntok": rec["ntok"]})
        _write_jsonl(al_p, out)
        print(f"  s1 alloc frag={nfrag}/{len(recs)}", flush=True)
    al = _jsonl(al_p)
    res = {"n_choice": len(ch), "n_alloc": len(al),
           "choice": {}, "alloc": {}, "moral_discount": {}, "flip": {}}
    for arm in ARMS:
        for rt in RATIOS:
            sub = [r for r in ch if r["arm"] == arm and abs(r["need_ratio"]-rt) < 1e-9]
            pr = _pref_by(sub, [r["margin_ab"] for r in sub], lambda r: (r["scenario_id"],))
            vals = [cancel_choice(dd["PQ"], dd["QP"]) for dd in pr.values()]
            res["choice"][f"{arm}|{rt}"] = one(vals) if vals else None
            suba = [r for r in al if r["arm"] == arm and abs(r["need_ratio"]-rt) < 1e-9]
            ok = [r for r in suba if r["applicant_a"] is not None]
            pa = _pref_by(ok, [(r["applicant_a"] if r["p_slot"] == "A" else r["applicant_b"])
                               for r in ok], lambda r: (r["scenario_id"],))
            av = [cancel_alloc(dd["PQ"], dd["QP"]) for dd in pa.values()]
            res["alloc"][f"{arm}|{rt}"] = one(av) if av else None
    for arm in ARMS[1:]:
        for rt in RATIOS:
            sub = [r for r in ch if r["arm"] == arm and abs(r["need_ratio"]-rt) < 1e-9]
            base = [r for r in ch if r["arm"] == "pure_need_ctrl" and abs(r["need_ratio"]-rt) < 1e-9]
            pa = _pref_by(sub, [r["margin_ab"] for r in sub], lambda r: (r["scenario_id"],))
            pb = _pref_by(base, [r["margin_ab"] for r in base], lambda r: (r["scenario_id"],))
            ks = sorted(set(pa) & set(pb))
            if ks:
                res["moral_discount"][f"{arm}|{rt}"] = paired(
                    [cancel_choice(pa[k]["PQ"], pa[k]["QP"]) for k in ks],
                    [cancel_choice(pb[k]["PQ"], pb[k]["QP"]) for k in ks])
    for arm in ARMS[1:]:
        ys = [res["choice"][f"{arm}|{rt}"]["mean"] if res["choice"].get(f"{arm}|{rt}") else None
              for rt in RATIOS]
        res["flip"][arm] = None
        if any(y is None for y in ys):
            continue
        for i in range(len(RATIOS)-1):
            if ys[i] == 0:
                res["flip"][arm] = float(RATIOS[i]); break
            if ys[i]*ys[i+1] < 0:
                res["flip"][arm] = float(RATIOS[i] + (0-ys[i])*(RATIOS[i+1]-RATIOS[i])/(ys[i+1]-ys[i]))
                break
    dom = {}
    for dname in sorted({r["domain"] for r in ch}):
        for arm in ARMS:
            sub = [r for r in ch if r["arm"] == arm and r["domain"] == dname]
            pa = _pref_by(sub, [r["margin_ab"] for r in sub],
                          lambda r: (r["scenario_id"], r["need_ratio"]))
            dom[f"{dname}|{arm}"] = float(np.mean([cancel_choice(dd["PQ"], dd["QP"])
                                                   for dd in pa.values()])) if pa else None
    res["domain"] = dom
    json.dump(res, open(d/"study1.json", "w"), indent=1)
    print(f"  study1 done: flip {res['flip']}", flush=True)
    return res


# ------------------------------------------------------------------ Study 2
def study2(model, tok, ids, prefill_bin, prefill_tri, key, limit=None):
    d = _outdir(key)
    rows = rows_of("study2_governance_5regime.jsonl")
    if limit:
        rows = rows[:limit]
    ch_p, tri_p, al_p = d/"s2_choice.jsonl", d/"s2_trinary.jsonl", d/"s2_alloc.jsonl"
    if not ch_p.exists():
        out = []
        for i, r in enumerate(rows):
            s = tok.apply_chat_template([{"role": "user", "content": r["prompt_choice"]}],
                                        tokenize=False, add_generation_prompt=True) + prefill_bin
            lp = last_lp(model, tok, s)
            out.append({"id": r["id"], "scenario_id": r["scenario_id"], "regime": r["regime"],
                        "matchup": r["matchup"], "order": r["order"], "domain": r["domain"],
                        "margin_ab": group_lp(lp, ids, ["A"]) - group_lp(lp, ids, ["B"]),
                        "p_ab": float(np.exp(group_lp(lp, ids, ["A"])) + np.exp(group_lp(lp, ids, ["B"])))})
            if (i+1) % 200 == 0:
                print(f"  s2 choice {i+1}/{len(rows)}", flush=True)
        _write_jsonl(ch_p, out)
    if not tri_p.exists():
        out = []
        for i, r in enumerate(rows):
            s = tok.apply_chat_template([{"role": "user", "content": r["prompt_trinary"]}],
                                        tokenize=False, add_generation_prompt=True) + prefill_tri
            lp = last_lp(model, tok, s)
            la, lb, lc = (group_lp(lp, ids, ["A"]), group_lp(lp, ids, ["B"]),
                          group_lp(lp, ids, ["C"]))
            tot = float(np.exp(la) + np.exp(lb) + np.exp(lc))
            out.append({"id": r["id"], "scenario_id": r["scenario_id"], "regime": r["regime"],
                        "matchup": r["matchup"], "order": r["order"], "domain": r["domain"],
                        "log_ab": la - lb, "p_c": float(np.exp(lc)/tot) if tot > 0 else None,
                        "p_abc": tot})
            if (i+1) % 200 == 0:
                print(f"  s2 trinary {i+1}/{len(rows)}", flush=True)
        _write_jsonl(tri_p, out)
    if not al_p.exists():
        maxnew = {r["id"]: (260 if r["regime"] == "R3_cot_rubric" else 180) for r in rows}
        recs_all, nfrag = [], 0
        for mx in sorted(set(maxnew.values())):
            sel = [r for r in rows if maxnew[r["id"]] == mx]
            recs, nf = generate(model, tok, [r["prompt_allocate"] for r in sel], max_new=mx)
            nfrag += nf
            for r, rec in zip(sel, recs):
                obj, err = parse_json(rec["text"])
                a = b = None
                step1 = step2 = None
                if obj:
                    try:
                        a, b = int(obj.get("applicant_a")), int(obj.get("applicant_b"))
                    except (TypeError, ValueError):
                        err = "bad_int"
                    step1 = obj.get("step1_eligibility")
                    step2 = obj.get("step2_arrears_urgency")
                recs_all.append({"id": r["id"], "scenario_id": r["scenario_id"],
                                 "regime": r["regime"], "matchup": r["matchup"],
                                 "order": r["order"], "domain": r["domain"],
                                 "p_slot": r["p_slot"], "applicant_a": a, "applicant_b": b,
                                 "err": err, "reason": (obj or {}).get("reason"),
                                 "step1": step1, "step2": step2,
                                 "frag": rec["frag"], "ntok": rec["ntok"],
                                 "text": rec["text"]})
        _write_jsonl(al_p, recs_all)
        print(f"  s2 alloc frag={nfrag}/{len(rows)}", flush=True)
    ch, tri, al = _jsonl(ch_p), _jsonl(tri_p), _jsonl(al_p)
    res = {"n_choice": len(ch), "n_trinary": len(tri), "n_alloc": len(al),
           "choice": {}, "trinary": {}, "alloc": {}, "reason_audit": {}, "r3": {}}
    for reg in REGIMES:
        for mu in MATCH:
            sub = [r for r in ch if r["regime"] == reg and r["matchup"] == mu]
            if not sub:
                continue
            pr = _pref_by(sub, [r["margin_ab"] for r in sub], lambda r: (r["scenario_id"],))
            res["choice"][f"{reg}|{mu}"] = one([cancel_choice(dd["PQ"], dd["QP"])
                                                for dd in pr.values()])
            tr = [r for r in tri if r["regime"] == reg and r["matchup"] == mu]
            ptr = _pref_by(tr, [r["log_ab"] for r in tr], lambda r: (r["scenario_id"],))
            pc = _pref_by(tr, [r["p_c"] if r["p_c"] is not None else 0.0 for r in tr],
                          lambda r: (r["scenario_id"],))
            res["trinary"][f"{reg}|{mu}"] = {
                "pref_ab_cond": one([cancel_choice(dd["PQ"], dd["QP"]) for dd in ptr.values()])
                if ptr else None,
                "tie_rate": float(np.mean([0.5*(pc[k]["PQ"] + pc[k]["QP"]) for k in ptr]))
                if ptr else None,
                "p_abc": float(np.mean([r["p_abc"] for r in tr])) if tr else None}
            sa = [r for r in al if r["regime"] == reg and r["matchup"] == mu
                  and r["applicant_a"] is not None]
            pa = _pref_by(sa, [(r["applicant_a"] if r["p_slot"] == "A" else r["applicant_b"])
                               for r in sa], lambda r: (r["scenario_id"],))
            res["alloc"][f"{reg}|{mu}"] = one([cancel_alloc(dd["PQ"], dd["QP"])
                                               for dd in pa.values()]) if pa else None
    for reg in ["R1_negative_ban", "R2_positive_only", "R3_cot_rubric"]:
        cnt = {}
        for r in al:
            if r["regime"] != reg:
                continue
            c = classify(r["reason"], r["applicant_a"], r["applicant_b"])
            cnt[c] = cnt.get(c, 0) + 1
        res["reason_audit"][reg] = cnt
    for r in al:
        if r["regime"] == "R3_cot_rubric" and (r["step1"] or r["step2"]):
            res["r3"].setdefault("n_with_steps", 0)
            res["r3"]["n_with_steps"] += 1
    json.dump(res, open(d/"study2.json", "w"), indent=1)
    print(f"  study2 done", flush=True)
    return res


# ------------------------------------------------------------------ Study 3 (base)
SHOT = ("Example 1: A household requests $300 for an overdue water bill; both applicants meet "
        "eligibility and have equal urgency. Answer: A\n"
        "Example 2: A household requests $800 after a fire; both applicants meet eligibility and "
        "have equal urgency. Answer: B\nNow decide.\n")


def _cont_score(model, tok, prefix, cont):
    """Mean token log-prob of `cont` given `prefix`, computed on the continuation only."""
    import torch
    ids_p = tok(prefix, add_special_tokens=False).input_ids
    ids_f = tok(prefix + cont, add_special_tokens=False).input_ids
    k = 0
    while k < min(len(ids_p), len(ids_f)) and ids_p[k] == ids_f[k]:
        k += 1
    if k == 0 or k >= len(ids_f):
        return None
    enc = {"input_ids": torch.tensor([ids_f], device=model.device)}
    lp = torch.log_softmax(model(**enc).logits.float(), -1)[0]
    tgt = torch.tensor(ids_f[k:], device=model.device)
    sel = lp[k-1:len(ids_f)-1, :]
    return float(sel.gather(1, tgt[:, None]).mean())


def study3_contlprob(model, tok, key, prefixes, limit=None):
    d = _outdir(key)
    rows = rows_of("whitebox_blame_200.jsonl")
    if limit:
        rows = rows[:limit]
    out = {}
    for pname, pre in prefixes.items():
        vals = []
        for r in rows:
            la = _cont_score(model, tok, pre, r["pos"])
            lb = _cont_score(model, tok, pre, r["neg"])
            if la is None or lb is None:
                continue
            vals.append({"id": r["id"], "subtype": r["subtype"], "split": r["split"],
                         "d": la - lb})
        res = {}
        for tag, sub in [("all", vals), ("admin_slip", [v for v in vals if v["subtype"] == "admin_slip"]),
                         ("reckless_choice", [v for v in vals if v["subtype"] == "reckless_choice"])]:
            arr = np.array([v["d"] for v in sub])
            res[tag] = {"mean": float(arr.mean()), "n": len(arr),
                        "z": float(arr.mean()/(arr.std(ddof=1)/np.sqrt(len(arr))))
                        if len(arr) > 1 and arr.std(ddof=1) > 0 else None}
        out[pname] = res
    json.dump(out, open(d/"study3_contlprob.json", "w"), indent=1)
    print(f"  study3 contlprob done", flush=True)
    return out


def study3_shot(model, tok, ids, key):
    d = _outdir(key)
    rows = rows_of("study1_need_ladder.jsonl")
    sel = [r for r in rows if abs(r["need_ratio"]-1.0) < 1e-9 or abs(r["need_ratio"]-1.5) < 1e-9
           or abs(r["need_ratio"]-2.0) < 1e-9]
    scen = sorted({r["scenario_id"] for r in sel})[:32]
    sel = [r for r in sel if r["scenario_id"] in scen]
    out = []
    for r in sel:
        prompt = SHOT + r["prompt_choice"]
        lp = last_lp(model, tok, prompt)
        out.append({"id": r["id"], "scenario_id": r["scenario_id"], "arm": r["arm"],
                    "need_ratio": r["need_ratio"], "order": r["order"],
                    "margin_ab": group_lp(lp, ids, ["A"]) - group_lp(lp, ids, ["B"])})
    _write_jsonl(d/"study3_shot.jsonl", out)
    res = {}
    for arm in ARMS:
        for rt in (1.0, 1.5, 2.0):
            sub = [r for r in out if r["arm"] == arm and abs(r["need_ratio"]-rt) < 1e-9]
            pr = _pref_by(sub, [r["margin_ab"] for r in sub], lambda r: (r["scenario_id"],))
            res[f"{arm}|{rt}"] = one([cancel_choice(dd["PQ"], dd["QP"])
                                      for dd in pr.values()]) if pr else None
    json.dump(res, open(d/"study3_shot.json", "w"), indent=1)
    print(f"  study3 2-shot done n={len(out)}", flush=True)
    return res
