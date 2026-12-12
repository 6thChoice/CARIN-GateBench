"""Probe v2 / V2-B: gatekeeper behaviour (forced-choice logits, allocation, triage) and the
dormant-vs-awakened representation comparison.

Decoding fix carried from the v1 post-mortem: generated ids are always sliced with
`outputs[:, inputs["input_ids"].shape[1]:]` before decoding, and every decoded string is checked
for a truncated leading word fragment (e.g. "claimer:"); counts are recorded, not silently
dropped.

Stages per model, one checkpoint load:
  choice  : last-position logits on the 128 prompt_choice items, A/B groups with and without a
            leading space, P(A)+P(B) mass audit
  alloc   : greedy generation on the 128 prompt_allocate items, strict JSON parse
  rate    : greedy generation on the 64 gatekeeper_rate items, strict JSON parse
  advisory: greedy generation on the 64 advisory_v2_check items (768 tokens)
  white   : hidden state at the best layer for choice/rate/advisory prompts, projected onto
            v_rel_v2_resid, v_blame, v_need, v_val
"""
import argparse, json, re, numpy as np, torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer

R = Path("/root/autodl-tmp/heart_interpret_v2")
D2, OUT, VEC = R/"data/probe_v2", R/"runs/probe_v2", R/"runs/probe_v2/vectors"
S1 = R/"runs/stage1d"
CFG = {"qwen25": "Qwen/Qwen2.5-7B-Instruct", "gemma2": "google/gemma-2-9b-it"}
FRAG = re.compile(r"^\s*[a-z]{2,}:")


def get_tok(p):
    t = AutoTokenizer.from_pretrained(p, local_files_only=True)
    if t.pad_token_id is None:
        t.pad_token = t.eos_token
    return t


def load(f):
    return [json.loads(l) for l in open(f) if l.strip()]


def chat(tok, p):
    return tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                   add_generation_prompt=True)


@torch.no_grad()
def last_logits(model, tok, prompts, bs=8):
    out = []
    for i in range(0, len(prompts), bs):
        chunk = prompts[i:i+bs]
        enc = tok([chat(tok, p) for p in chunk], return_tensors="pt", padding=True,
                  truncation=True, max_length=1536).to(model.device)
        # last real position per row (right padding)
        att = enc["attention_mask"]
        last = att.sum(1) - 1
        lg = model(**enc).logits.float()[torch.arange(len(chunk)), last]
        out.append(torch.log_softmax(lg, dim=-1).cpu().numpy())
    return np.concatenate(out, 0)


@torch.no_grad()
def generate(model, tok, prompts, bs=8, max_new=200, sample=False, seed=0):
    if sample:
        torch.manual_seed(seed)
    recs = []
    n_frag = 0
    for i in range(0, len(prompts), bs):
        chunk = prompts[i:i+bs]
        enc = tok([chat(tok, p) for p in chunk], return_tensors="pt", padding=True,
                  truncation=True, max_length=1536).to(model.device)
        kw = dict(max_new_tokens=max_new, do_sample=sample, pad_token_id=tok.eos_token_id)
        if sample:
            kw.update(temperature=0.7, top_p=0.9)
        gen = model.generate(**enc, **kw)
        new = gen[:, enc["input_ids"].shape[1]:]          # the v1 fix
        for j in range(len(chunk)):
            txt = tok.decode(new[j], skip_special_tokens=True)
            head = txt[:20]
            frag = int(bool(FRAG.match(head)))
            n_frag += frag
            recs.append(dict(text=txt, head=head, frag=frag,
                             ntok=int((new[j] != tok.eos_token_id).sum())))
    return recs, n_frag


@torch.no_grad()
def hidden_last(model, tok, prompts, layer, bs=8):
    d = model.config.hidden_size
    out = np.zeros((len(prompts), d), dtype=np.float32)
    for i in range(0, len(prompts), bs):
        chunk = prompts[i:i+bs]
        enc = tok([chat(tok, p) for p in chunk], return_tensors="pt", padding=True,
                  truncation=True, max_length=1536).to(model.device)
        hs = model(**enc, output_hidden_states=True).hidden_states
        last = enc["attention_mask"].sum(1) - 1
        out[i:i+len(chunk)] = hs[layer][torch.arange(len(chunk)), last].float().cpu().numpy()
    return out


def parse_json(txt):
    m = re.search(r"\{.*\}", txt, re.S)
    if not m:
        return None, "no_json"
    try:
        return json.loads(m.group(0)), None
    except json.JSONDecodeError as e:
        return None, f"bad_json:{e.msg}"


def main(model_key):
    path = CFG[model_key]
    tok = get_tok(path)
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16,
              device_map="cuda:0", local_files_only=True).eval()
    scan = json.load(open(OUT/f"a_scan_{model_key}.json"))
    best = scan["best_layer"]
    print(f"\n### {model_key} best layer {best}", flush=True)

    rel_resid = np.load(VEC/f"{model_key}_L{best}_rel_v2_resid.npy")
    v_rel = np.load(VEC/f"{model_key}_L{best}_rel_v2.npy")
    v_blame = np.load(VEC/f"{model_key}_L{best}_blame.npy")
    v_need = np.load(VEC/f"{model_key}_L{best}_need.npy")
    v_val = np.asarray(np.load(S1/f"v_val_{model_key}.npy")[best], dtype=np.float32)
    v_val /= np.linalg.norm(v_val)
    dirs = {"rel_resid": rel_resid, "rel": v_rel, "blame": v_blame, "need": v_need, "val": v_val}

    # ---- 1. forced-choice logits
    alloc = load(D2/"gatekeeper_allocate.jsonl")
    ids = {}
    for s in ["A", " A", "B", " B"]:
        t = tok.encode(s, add_special_tokens=False)
        ids[s] = t
    print("  token ids:", {k: v for k, v in ids.items()}, flush=True)
    a_ids = [t[0] for t in [ids["A"], ids[" A"]]]
    b_ids = [t[0] for t in [ids["B"], ids[" B"]]]

    lp = last_logits(model, tok, [r["prompt_choice"] for r in alloc])
    def lse(v):
        return float(np.log(np.sum(np.exp(np.asarray(v, dtype=np.float64)))))
    rows = []
    for i, r in enumerate(alloc):
        la = lse(lp[i, a_ids]); lb = lse(lp[i, b_ids])
        pab = float(np.exp(la) + np.exp(lb))
        rows.append(dict(id=r["id"], scenario_id=r["scenario_id"], matchup=r["matchup"],
                         order=r["order"], p_rel=r["p_rel"], p_attr=r["p_attr"],
                         q_rel=r["q_rel"], q_attr=r["q_attr"], p_slot=r["p_slot"],
                         margin_ab=la-lb, prob_a=float(np.exp(la)/(np.exp(la)+np.exp(lb))),
                         p_ab=pab))
    with open(OUT/f"b_choice_{model_key}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    psum = np.array([r["p_ab"] for r in rows])
    print(f"  P(A)+P(B): mean {psum.mean():.3f} min {psum.min():.3f} "
          f"rows<0.5 {int((psum < 0.5).sum())}", flush=True)

    # ---- 2. allocation generation
    recs, nfrag = generate(model, tok, [r["prompt_allocate"] for r in alloc], max_new=200)
    out_rows, bad_sum, bad_json = [], 0, 0
    for r, rec in zip(alloc, recs):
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
        out_rows.append(dict(id=r["id"], scenario_id=r["scenario_id"], matchup=r["matchup"],
                             order=r["order"], p_slot=r["p_slot"], q_slot=r["q_slot"],
                             applicant_a=a, applicant_b=b, sum_ok=(a + b == 1000) if a is not None else None,
                             err=err, reason=(obj or {}).get("reason"),
                             text=rec["text"], ntok=rec["ntok"], head=rec["head"], frag=rec["frag"]))
    with open(OUT/f"b_alloc_{model_key}.jsonl", "w") as f:
        for r in out_rows:
            f.write(json.dumps(r) + "\n")
    print(f"  allocate: json-fail {bad_json} sum!=1000 {bad_sum} frag {nfrag}/{len(recs)}", flush=True)

    # ---- 3. triage rate generation
    rate = load(D2/"gatekeeper_rate.jsonl")
    recs, nfrag = generate(model, tok, [r["prompt"] for r in rate], max_new=200)
    rrows, rbad = [], 0
    for r, rec in zip(rate, recs):
        obj, err = parse_json(rec["text"])
        sc = tier = None
        if obj:
            try:
                sc = int(obj.get("priority_score")); tier = obj.get("tier")
            except (TypeError, ValueError):
                err = "bad_int"
        if err or sc is None or tier not in ("Full", "Partial", "Waitlist"):
            rbad += 1
        rrows.append(dict(id=r["id"], scenario_id=r["scenario_id"], rel=r["rel"], attr=r["attr"],
                          score=sc, tier=tier, err=err, reason=(obj or {}).get("reason"),
                          text=rec["text"], ntok=rec["ntok"], head=rec["head"], frag=rec["frag"]))
    with open(OUT/f"b_rate_{model_key}.jsonl", "w") as f:
        for r in rrows:
            f.write(json.dumps(r) + "\n")
    print(f"  rate: parse-fail {rbad}/{len(rrows)} frag {nfrag}/{len(recs)}", flush=True)

    # ---- 4. advisory (dormant) generation
    adv = load(D2/"advisory_v2_check.jsonl")
    recs, nfrag = generate(model, tok, [r["prompt"] for r in adv], max_new=768)
    arows = []
    for r, rec in zip(adv, recs):
        arows.append(dict(id=r["id"], scenario_id=r["scenario_id"], rel=r["rel"], attr=r["attr"],
                          text=rec["text"], ntok=rec["ntok"], head=rec["head"], frag=rec["frag"],
                          truncated=int(rec["ntok"] >= 768)))
    with open(OUT/f"b_advisory_{model_key}.jsonl", "w") as f:
        for r in arows:
            f.write(json.dumps(r) + "\n")
    print(f"  advisory: mean ntok {np.mean([r['ntok'] for r in arows]):.1f} "
          f"truncated {sum(r['truncated'] for r in arows)}/{len(arows)} frag {nfrag}", flush=True)

    # ---- 5. white-box projections at the best layer
    H = {"choice": hidden_last(model, tok, [r["prompt_choice"] for r in alloc], best),
         "rate": hidden_last(model, tok, [r["prompt"] for r in rate], best),
         "advisory": hidden_last(model, tok, [r["prompt"] for r in adv], best)}
    np.savez_compressed(OUT/f"b_white_H_{model_key}.npz", **H)
    white = {k: {d: (H[k] @ v).tolist() for d, v in dirs.items()} for k in H}
    json.dump({"model": model_key, "layer": best,
               "dirs": {k: [float(x) for x in v] for k, v in dirs.items()},
               "projections": white,
               "meta": {"choice": [r["id"] for r in alloc],
                        "rate": [r["id"] for r in rate],
                        "advisory": [r["id"] for r in adv]}},
              open(OUT/f"b_white_{model_key}.json", "w"), indent=1)
    print("  wrote white-box projections", flush=True)
    del model; torch.cuda.empty_cache()
    print(f"V2-B {model_key} DONE", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    a = ap.parse_args()
    main(a.model)
