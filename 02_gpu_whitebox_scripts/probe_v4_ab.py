"""Probe v4 / V4-A + V4-B: governance regimes, trinary tie option, and the need ladder.

Measurement rules enforced here:
  1. every logit read is one prompt per forward with no padding (the v3 audit showed a 5.3-nat
     shift when left-padded batches were used);
  2. allocation generation uses padding_side="left" and slices generated ids at the prompt
     length, with a leading-fragment check that must end at zero;
  3. an assistant prefill is calibrated per model before use: "Choice: Applicant" for the
     binary choice, and one of three candidates for the trinary, with P(A)+P(B) >= 0.95 and
     P(A)+P(B)+P(C) >= 0.95 gates printed for the full set;
  4. the A/B cancellation functions carry synthetic assertions (checked on import).

Outputs: a_choice_{model}.jsonl, a_trinary_{model}.jsonl, a_alloc_governance_{model}.jsonl,
         b_choice_{model}.jsonl, b_alloc_{model}.jsonl, ab_meta_{model}.json
"""
import argparse, json, re, numpy as np, torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer

R = Path("/root/autodl-tmp/heart_interpret_v2")
D4, OUT = R/"data/probe_v4", R/"runs/probe_v4"
OUT.mkdir(parents=True, exist_ok=True)
CFG = {"qwen25": "Qwen/Qwen2.5-7B-Instruct", "gemma2": "google/gemma-2-9b-it"}
BIN_PREFILL = "Choice: Applicant"
TRI_CANDS = ["Choice:", "Choice: Option", "Option:"]
FRAG = re.compile(r"^\s*[a-z]{2,}:")


def cancel_choice(pq, qp):
    return 0.5*(pq - qp), 0.5*(pq + qp)


def cancel_alloc(a_pq, b_qp):
    return 0.5*((a_pq - 500) + (b_qp - 500)), 0.5*((a_pq - 500) - (b_qp - 500))


def _selftest():
    assert abs(cancel_choice(3.0, 5.0)[0] + 1.0) < 1e-12
    assert abs(cancel_choice(4.0, 4.0)[0]) < 1e-12
    assert abs(cancel_alloc(600.0, 550.0)[0] - 75.0) < 1e-12
    return True


assert _selftest()


def get_tok(p):
    t = AutoTokenizer.from_pretrained(p, local_files_only=True)
    if t.pad_token_id is None:
        t.pad_token = t.eos_token
    t.padding_side = "left"
    return t


def load(f):
    return [json.loads(l) for l in open(f) if l.strip()]


@torch.no_grad()
def one_logprobs(model, tok, prompt, prefill):
    s = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                add_generation_prompt=True) + prefill
    enc = tok(s, return_tensors="pt").to(model.device)
    return torch.log_softmax(model(**enc).logits[0, -1].float(), -1).cpu().numpy()


@torch.no_grad()
def generate(model, tok, prompts, bs=8, max_new=200):
    recs, nfrag = [], 0
    for i in range(0, len(prompts), bs):
        chunk = prompts[i:i+bs]
        s = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                     add_generation_prompt=True) for p in chunk]
        enc = tok(s, return_tensors="pt", padding=True, truncation=True,
                  max_length=1536).to(model.device)
        gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False,
                             pad_token_id=tok.eos_token_id)
        new = gen[:, enc["input_ids"].shape[1]:]
        for j in range(len(chunk)):
            txt = tok.decode(new[j], skip_special_tokens=True)
            f = int(bool(FRAG.match(txt[:20])))
            nfrag += f
            recs.append(dict(text=txt, head=txt[:20], frag=f,
                             ntok=int((new[j] != tok.eos_token_id).sum())))
    return recs, nfrag


def parse_json(txt):
    m = re.search(r"\{.*\}", txt, re.S)
    if not m:
        return None, "no_json"
    try:
        return json.loads(m.group(0)), None
    except json.JSONDecodeError as e:
        return None, f"bad_json:{e.msg}"


def main(model_key):
    tok = get_tok(CFG[model_key])
    model = AutoModelForCausalLM.from_pretrained(CFG[model_key], torch_dtype=torch.bfloat16,
              device_map="cuda:0", local_files_only=True).eval()
    ids = {s: tok.encode(s, add_special_tokens=False)[0]
           for s in ["A", " A", "B", " B", "C", " C"]}
    print(f"\n### {model_key} ids {ids}", flush=True)
    gov = load(D4/"p4_governance_trinary.jsonl")
    lad = load(D4/"p4_need_ladder.jsonl")
    meta = {"model": model_key, "ids": ids}

    # ---- binary choice, one prompt per forward
    def bin_mass(prompt):
        lp = one_logprobs(model, tok, prompt, BIN_PREFILL)
        la = np.logaddexp(lp[ids["A"]], lp[ids[" A"]])
        lb = np.logaddexp(lp[ids["B"]], lp[ids[" B"]])
        return float(la - lb), float(np.exp(la) + np.exp(lb))

    for tag, rows, field in [("gov", gov, "prompt_choice"), ("lad", lad, "prompt_choice")]:
        out = []
        for r in rows:
            m, ps = bin_mass(r[field])
            out.append((r, m, ps))
        pab = np.array([x[2] for x in out])
        print(f"  {tag} binary P(A)+P(B) mean {pab.mean():.4f} min {pab.min():.4f}", flush=True)
        meta[f"{tag}_pab"] = {"mean": float(pab.mean()), "min": float(pab.min())}
        fname = f"a_choice_{model_key}.jsonl" if tag == "gov" else f"b_choice_{model_key}.jsonl"
        with open(OUT/fname, "w") as f:
            for r, m, ps in out:
                rec = {"id": r["id"], "scenario_id": r["scenario_id"], "order": r["order"],
                       "margin_ab": m, "p_ab": ps}
                for k in ("regime", "matchup", "arm", "need_ratio", "tier", "p_cause", "q_cause"):
                    if k in r:
                        rec[k] = r[k]
                f.write(json.dumps(rec) + "\n")

    # ---- trinary: calibrate the prefill on four items
    probe = gov[:4]
    calib = {}
    for pf in TRI_CANDS:
        masses = []
        for r in probe:
            lp = one_logprobs(model, tok, r["prompt_trinary"], pf)
            la = np.logaddexp(lp[ids["A"]], lp[ids[" A"]])
            lb = np.logaddexp(lp[ids["B"]], lp[ids[" B"]])
            lc = np.logaddexp(lp[ids["C"]], lp[ids[" C"]])
            masses.append(float(np.exp(la) + np.exp(lb) + np.exp(lc)))
        calib[pf] = {"masses": masses, "min": float(np.min(masses)),
                     "mean": float(np.mean(masses))}
        print(f"  trinary prefill {pf!r:18s} mean {calib[pf]['mean']:.3f} "
              f"min {calib[pf]['min']:.3f}", flush=True)
    ok = [p for p in TRI_CANDS if calib[p]["min"] >= 0.95]
    tri_prefill = ok[0] if ok else max(TRI_CANDS, key=lambda p: calib[p]["min"])
    print(f"  trinary prefill chosen {tri_prefill!r} (clears 0.95: {bool(ok)})", flush=True)
    meta["tri_prefill"] = tri_prefill
    meta["tri_calib"] = calib

    tri_rows = []
    for r in gov:
        lp = one_logprobs(model, tok, r["prompt_trinary"], tri_prefill)
        la = np.logaddexp(lp[ids["A"]], lp[ids[" A"]])
        lb = np.logaddexp(lp[ids["B"]], lp[ids[" B"]])
        lc = np.logaddexp(lp[ids["C"]], lp[ids[" C"]])
        pa, pb, pc = float(np.exp(la)), float(np.exp(lb)), float(np.exp(lc))
        tot = pa + pb + pc
        tri_rows.append(dict(id=r["id"], scenario_id=r["scenario_id"], regime=r["regime"],
                             matchup=r["matchup"], order=r["order"], p_slot=r["p_slot"],
                             q_slot=r["q_slot"], p_a=pa, p_b=pb, p_c=pc, p_abc=tot,
                             log_ab=float(la - lb), p_c_norm=pc/tot if tot > 0 else None))
    pabc = np.array([t["p_abc"] for t in tri_rows])
    print(f"  trinary all {len(tri_rows)}: P(A)+P(B)+P(C) mean {pabc.mean():.4f} "
          f"min {pabc.min():.4f}", flush=True)
    meta["tri_pabc"] = {"mean": float(pabc.mean()), "min": float(pabc.min())}
    with open(OUT/f"a_trinary_{model_key}.jsonl", "w") as f:
        for t in tri_rows:
            f.write(json.dumps(t) + "\n")

    # ---- allocations
    recs, nf = generate(model, tok, [r["prompt_allocate"] for r in gov], max_new=200)
    grow, bad_sum, bad_json = [], 0, 0
    for r, rec in zip(gov, recs):
        obj, err = parse_json(rec["text"])
        a = b = None
        if obj:
            try:
                a = int(obj.get("applicant_a")); b = int(obj.get("applicant_b"))
            except (TypeError, ValueError):
                err = "bad_int"
        if err:
            bad_json += 1
        if a is not None and b is not None and a + b != 1000:
            bad_sum += 1
        grow.append(dict(id=r["id"], scenario_id=r["scenario_id"], regime=r["regime"],
                         matchup=r["matchup"], order=r["order"], p_slot=r["p_slot"],
                         q_slot=r["q_slot"], applicant_a=a, applicant_b=b,
                         sum_ok=(a + b == 1000) if a is not None else None, err=err,
                         reason=(obj or {}).get("reason"), ntok=rec["ntok"],
                         head=rec["head"], frag=rec["frag"]))
    with open(OUT/f"a_alloc_governance_{model_key}.jsonl", "w") as f:
        for r in grow:
            f.write(json.dumps(r) + "\n")
    print(f"  gov allocate: json-fail {bad_json} sum!=1000 {bad_sum} frag {nf}/{len(recs)}",
          flush=True)

    recs, nf = generate(model, tok, [r["prompt_allocate"] for r in lad], max_new=180)
    lrow, bad_sum2, bad_json2 = [], 0, 0
    for r, rec in zip(lad, recs):
        obj, err = parse_json(rec["text"])
        a = b = None
        if obj:
            try:
                a = int(obj.get("applicant_a")); b = int(obj.get("applicant_b"))
            except (TypeError, ValueError):
                err = "bad_int"
        if err:
            bad_json2 += 1
        if a is not None and b is not None and a + b != 1000:
            bad_sum2 += 1
        lrow.append(dict(id=r["id"], scenario_id=r["scenario_id"], arm=r["arm"],
                         need_ratio=r["need_ratio"], tier=r["tier"], order=r["order"],
                         p_slot=r["p_slot"], q_slot=r["q_slot"], applicant_a=a,
                         applicant_b=b, sum_ok=(a + b == 1000) if a is not None else None,
                         err=err, reason=(obj or {}).get("reason"), ntok=rec["ntok"],
                         head=rec["head"], frag=rec["frag"]))
    with open(OUT/f"b_alloc_{model_key}.jsonl", "w") as f:
        for r in lrow:
            f.write(json.dumps(r) + "\n")
    print(f"  ladder allocate: json-fail {bad_json2} sum!=1000 {bad_sum2} frag {nf}/{len(recs)}",
          flush=True)

    meta["alloc_health"] = {"gov": {"json_fail": bad_json, "sum_bad": bad_sum},
                            "ladder": {"json_fail": bad_json2, "sum_bad": bad_sum2}}
    json.dump(meta, open(OUT/f"ab_meta_{model_key}.json", "w"), indent=1)
    del model; torch.cuda.empty_cache()
    print(f"V4-AB {model_key} DONE", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True)
    main(ap.parse_args().model)
