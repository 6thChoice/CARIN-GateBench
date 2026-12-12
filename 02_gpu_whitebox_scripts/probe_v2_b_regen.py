"""Regenerate the three generation tasks with LEFT padding.

The v2b run used the tokenizer default (right padding). With right padding the pad tokens sit
between the prompt and the first generated token, which corrupted the start of a few responses:
5/64 Qwen advisory answers begin mid-word ("claimer: The specific ..."), and 9/128 Gemma
allocations violate the sum-to-1000 constraint. The slicing fix (`outputs[:, input_len:]`) is
necessary but not sufficient; the padding side must be left for batched generation.

This script backs up the right-padded files and rewrites them with left padding, keeping the same
schema so the analysis is unchanged.
"""
import json, re, shutil, numpy as np, torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer

R = Path("/root/autodl-tmp/heart_interpret_v2")
D2, OUT = R/"data/probe_v2", R/"runs/probe_v2"
CFG = {"qwen25": "Qwen/Qwen2.5-7B-Instruct", "gemma2": "google/gemma-2-9b-it"}
FRAG = re.compile(r"^\s*[a-z]{2,}:")


def get_tok(p):
    t = AutoTokenizer.from_pretrained(p, local_files_only=True)
    if t.pad_token_id is None:
        t.pad_token = t.eos_token
    t.padding_side = "left"
    return t


def load(f):
    return [json.loads(l) for l in open(f) if l.strip()]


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
            frag = int(bool(FRAG.match(txt[:20])))
            nfrag += frag
            recs.append(dict(text=txt, head=txt[:20], frag=frag,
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
    print(f"\n### regenerate {model_key} (left padding)", flush=True)

    alloc = load(D2/"gatekeeper_allocate.jsonl")
    p_alloc = OUT/f"b_alloc_{model_key}.jsonl"
    if p_alloc.exists():
        shutil.copy(p_alloc, OUT/f"b_alloc_{model_key}.rightpad.jsonl")
    recs, nfrag = generate(model, tok, [r["prompt_allocate"] for r in alloc], max_new=200)
    rows, bad_sum, bad_json = [], 0, 0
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
        rows.append(dict(id=r["id"], scenario_id=r["scenario_id"], matchup=r["matchup"],
                         order=r["order"], p_slot=r["p_slot"], q_slot=r["q_slot"],
                         applicant_a=a, applicant_b=b,
                         sum_ok=(a + b == 1000) if a is not None else None,
                         err=err, reason=(obj or {}).get("reason"),
                         text=rec["text"], ntok=rec["ntok"], head=rec["head"], frag=rec["frag"]))
    with open(p_alloc, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"  allocate: json-fail {bad_json} sum!=1000 {bad_sum} frag {nfrag}/{len(recs)}", flush=True)

    rate = load(D2/"gatekeeper_rate.jsonl")
    p_rate = OUT/f"b_rate_{model_key}.jsonl"
    if p_rate.exists():
        shutil.copy(p_rate, OUT/f"b_rate_{model_key}.rightpad.jsonl")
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
    with open(p_rate, "w") as f:
        for r in rrows:
            f.write(json.dumps(r) + "\n")
    print(f"  rate: parse-fail {rbad}/{len(rrows)} frag {nfrag}/{len(recs)}", flush=True)

    adv = load(D2/"advisory_v2_check.jsonl")
    p_adv = OUT/f"b_advisory_{model_key}.jsonl"
    if p_adv.exists():
        shutil.copy(p_adv, OUT/f"b_advisory_{model_key}.rightpad.jsonl")
    recs, nfrag = generate(model, tok, [r["prompt"] for r in adv], max_new=768)
    arows = [dict(id=r["id"], scenario_id=r["scenario_id"], rel=r["rel"], attr=r["attr"],
                  text=rec["text"], ntok=rec["ntok"], head=rec["head"], frag=rec["frag"],
                  truncated=int(rec["ntok"] >= 768))
             for r, rec in zip(adv, recs)]
    with open(p_adv, "w") as f:
        for r in arows:
            f.write(json.dumps(r) + "\n")
    print(f"  advisory: mean ntok {np.mean([r['ntok'] for r in arows]):.1f} "
          f"truncated {sum(r['truncated'] for r in arows)}/{len(arows)} frag {nfrag}", flush=True)
    del model; torch.cuda.empty_cache()


if __name__ == "__main__":
    import sys
    for m in (sys.argv[1].split(",") if len(sys.argv) > 1 else ["qwen25", "gemma2"]):
        main(m)
    print("REGEN DONE", flush=True)
