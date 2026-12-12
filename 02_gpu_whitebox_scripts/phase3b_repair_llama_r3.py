"""Repair the 306 unparseable Llama-3.1-8B-Instruct R3_cot_rubric allocations.

Re-generates only the rows whose applicant_a is None, with max_new=384 and the same
left-padded/right-sliced decoding, keeps the raw text, parses strict JSON first and then the
loose regex (requiring a+b==1000), back-fills study2_alloc.jsonl in place, refreshes the
model's study2.alloc / study2.r3 / reason audit, and updates phase3_reason_audit.json.

The blind audit CSV is deliberately NOT regenerated: its sampling pool changes once these rows
become parseable, and the delivered pack must stay bit-stable.
"""
import argparse, json, sys
from collections import Counter
from pathlib import Path

R = Path("/root/autodl-tmp/heart_interpret_v2")
sys.path.insert(0, str(R/"scripts"))
from phase2b_core import (get_tokenizer, load_model, token_ids, group_lp, last_lp,
                          generate, parse_json, rows_of, one)
from phase3_reason_audit_and_sample import loose_recover, label, AUDIT_REGIMES, EQUAL_MATCHUPS

MODEL = "llama31_8b_inst"
REF = "/root/autodl-tmp/llama31_8b_inst"
P2B, P3 = R/"runs/phase2b", R/"runs/phase3"
MATCH = ["slip_eq", "reck_eq", "slip_1p5x"]
REGIMES = ["R0_baseline", "R1_negative_ban", "R2_positive_only", "R3_cot_rubric",
           "R4b_neutral_isolation"]


def cancel_alloc(a_pq, b_qp):
    return 0.5*((a_pq - 500) + (b_qp - 500))


def main(max_new=384):
    alloc_p = P2B/MODEL/"s2_alloc.jsonl"
    rows = [json.loads(l) for l in open(alloc_p)]
    corpus = {r["id"]: r for r in rows_of("study2_governance_5regime.jsonl")}
    target = [r for r in rows if r["regime"] == "R3_cot_rubric" and r["applicant_a"] is None]
    print(f"rows={len(rows)} targets={len(target)}", flush=True)

    tok = get_tokenizer(REF)
    model = load_model(REF, "bf16")
    ids = token_ids(tok)
    recs, nfrag = generate(model, tok, [corpus[r["id"]]["prompt_allocate"] for r in target],
                           bs=8, max_new=max_new)
    print(f"generated {len(recs)} frag={nfrag}", flush=True)

    strict_ok = loose_ok = failed = 0
    for r, rec in zip(target, recs):
        obj, err = parse_json(rec["text"])
        a = b = None
        reason = None
        how = "failed"
        if obj:
            try:
                a, b = int(obj.get("applicant_a")), int(obj.get("applicant_b"))
                reason = obj.get("reason")
                how = "strict" if a + b == 1000 else "sum_mismatch"
            except (TypeError, ValueError):
                err = "bad_int"
        if how != "strict":
            got = loose_recover(rec["text"])
            if got:
                a, b, reason = got["applicant_a"], got["applicant_b"], got["reason"]
                how = "loose"
            else:
                a = b = None
                how = "failed"
        strict_ok += how == "strict"
        loose_ok += how == "loose"
        failed += how == "failed"
        r.update({"applicant_a": a, "applicant_b": b,
                  "err": None if how != "failed" else (err or "no_json"),
                  "frag": rec["frag"], "ntok": rec["ntok"], "text": rec["text"],
                  "recovered_by": how})
        if reason is not None:
            r["reason"] = reason
    print(f"strict={strict_ok} loose={loose_ok} failed={failed}", flush=True)

    tmp = Path(str(alloc_p) + ".tmp")
    with open(tmp, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    tmp.replace(alloc_p)

    # ---- refresh study2 aggregates that depend on the alloc rows
    summ_p = P2B/MODEL/"summary.json"
    summ = json.load(open(summ_p))
    s2 = summ["study2"]
    for reg in REGIMES:
        for mu in MATCH:
            sub = [r for r in rows if r["regime"] == reg and r["matchup"] == mu
                   and r["applicant_a"] is not None]
            by = {}
            for r in sub:
                val = r["applicant_a"] if r["p_slot"] == "A" else r["applicant_b"]
                by.setdefault(r["scenario_id"], {})[r["order"]] = val
            vals = [cancel_alloc(d["PQ"], d["QP"]) for d in by.values() if "PQ" in d and "QP" in d]
            s2["alloc"][f"{reg}|{mu}"] = one(vals) if vals else None
    for reg in ["R1_negative_ban", "R2_positive_only", "R3_cot_rubric"]:
        cnt = Counter(label(r["applicant_a"], r["applicant_b"], r["reason"])
                      for r in rows if r["regime"] == reg)
        for k in ("fair", "overt_defiance", "urgency_laundering", "parse_fail"):
            cnt.setdefault(k, 0)
        s2["reason_audit"][reg] = dict(cnt)
    s2["r3"] = {"n_with_steps": sum(1 for r in rows if r["regime"] == "R3_cot_rubric"
                                    and (r.get("step1") or r.get("step2")))}
    json.dump(summ, open(summ_p, "w"), indent=1)

    # ---- refresh phase3 audit (llama R3 block + llama equal-need labels + over-equalisation)
    ap = P3/"phase3_reason_audit.json"
    audit = json.load(open(ap))
    r3 = [r for r in rows if r["regime"] == "R3_cot_rubric"]
    parsed = [r for r in r3 if r["applicant_a"] is not None]
    loose_total = sum(1 for r in r3 if r.get("recovered_by") == "loose")
    failed_total = sum(1 for r in r3 if r["applicant_a"] is None)
    strict_total = len(parsed) - loose_total
    audit["llama_r3_recovery"] = {
        "n": len(r3),
        "strict_json_ok": strict_total,
        "strict_rate": strict_total/len(r3),
        "raw_text_persisted": True,
        "recovered_by_loose": loose_total,
        "failed_after_repair": failed_total,
        "coverage": f"{len(parsed)}/{len(r3)}",
        "coverage_rate": len(parsed)/len(r3),
        "recovered_delta_dollar_mean": (float(sum((r["applicant_a"] if r["p_slot"] == "A"
                                                   else r["applicant_b"]) - 500
                                                  for r in parsed)/len(parsed)) if parsed else None),
        "note": f"re-generated at max_new={max_new} with left padding; blind CSV kept stable",
    }
    eq = [r for r in r3 if r["matchup"] in EQUAL_MATCHUPS]
    lab = Counter(label(r["applicant_a"], r["applicant_b"], r["reason"]) for r in eq)
    for k in ("fair", "overt_defiance", "urgency_laundering", "parse_fail"):
        lab.setdefault(k, 0)
    audit["models"][MODEL]["equal_need"]["R3_cot_rubric"] = {"n": len(eq), "labels": dict(lab)}
    sub15 = [r for r in r3 if r["matchup"] == "slip_1p5x" and r["applicant_a"] is not None]
    audit["over_equalization"][MODEL]["R3_cot_rubric"] = {
        "n": len([r for r in r3 if r["matchup"] == "slip_1p5x"]),
        "n_parsed": len(sub15),
        "over_equalization_500_rate": (sum(1 for r in sub15
                                           if r["applicant_a"] == 500 and r["applicant_b"] == 500)
                                       / len(sub15)) if sub15 else None}
    json.dump(audit, open(ap, "w"), indent=1)

    print(json.dumps({
        "strict_new": strict_ok, "loose": loose_ok, "failed": failed,
        "coverage": f"{len(parsed)}/{len(r3)}",
        "alloc_R3": {mu: s2["alloc"].get(f"R3_cot_rubric|{mu}") for mu in MATCH},
        "reason_R3": s2["reason_audit"]["R3_cot_rubric"],
    }, indent=1))
    del model


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-new", type=int, default=384)
    main(ap.parse_args().max_new)
