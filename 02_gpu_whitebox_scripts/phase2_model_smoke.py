"""Phase 2a smoke load and prefill calibration, one model per invocation.

Per model: bf16 load time, peak GPU memory, four single-item unfinished forwards on
p4_governance_trinary (batch_size=1, no padding), one 180-token left-padded greedy generation,
the A/ A/B/ B/C/ C token ids, and for instruct checkpoints the binary and trinary prefill mass
calibration. Base checkpoints get a plain-text continuation log-prob check instead.

Results are merged into runs/phase2/model_smoke_check.json so the manifest can be assembled
after all models are present.
"""
import argparse, json, re, time, numpy as np, torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer

R = Path("/root/autodl-tmp/heart_interpret_v2")
D4, OUT = R/"data/probe_v4", R/"runs/phase2"
OUT.mkdir(parents=True, exist_ok=True)
BIN_CANDS = ["", "Choice: Applicant", "Choice:"]
TRI_CANDS = ["Choice:", "Choice: Option", "Option:"]
FRAG = re.compile(r"^\s*[a-z]{2,}:")


def get_tok(ref):
    t = AutoTokenizer.from_pretrained(ref, local_files_only=True)
    if t.pad_token_id is None:
        t.pad_token = t.eos_token
    return t


@torch.no_grad()
def one_lp(model, tok, text):
    enc = tok(text, return_tensors="pt").to(model.device)
    return torch.log_softmax(model(**enc).logits[0, -1].float(), -1).cpu().numpy()


def mass(lp, ids, letters):
    tot = 0.0
    for L in letters:
        tot += float(np.exp(np.logaddexp(lp[ids[L]], lp[ids[" " + L]])))
    return tot


@torch.no_grad()
def generate(model, tok, prompt, max_new=180):
    tok.padding_side = "left"
    s = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                add_generation_prompt=True)
    enc = tok(s, return_tensors="pt").to(model.device)
    gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False,
                         pad_token_id=tok.eos_token_id)
    new = gen[:, enc["input_ids"].shape[1]:]
    txt = tok.decode(new[0], skip_special_tokens=True)
    return txt, int((new[0] != tok.eos_token_id).sum()), int(bool(FRAG.match(txt[:20])))


def main(key, ref, instruct, quant):
    rows = [json.loads(l) for l in open(D4/"p4_governance_trinary.jsonl")][:4]
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    kw = dict(torch_dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True)
    if quant == "8bit":
        kw = dict(load_in_8bit=True, device_map="cuda:0", local_files_only=True)
    elif quant == "4bit":
        kw = dict(load_in_4bit=True, device_map="cuda:0", local_files_only=True,
                  bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(ref, **kw).eval()
    load_s = time.time() - t0
    cfg = model.config
    res = {"key": key, "ref": ref, "instruct": instruct, "quant": quant,
           "layers": cfg.num_hidden_layers, "hidden_size": cfg.hidden_size,
           "vocab": cfg.vocab_size, "load_seconds": round(load_s, 1),
           "load_peak_alloc_gb": round(torch.cuda.max_memory_allocated()/1e9, 2)}
    print(f"### {key}: L={res['layers']} d={res['hidden_size']} load {load_s:.1f}s "
          f"peak {res['load_peak_alloc_gb']} GB", flush=True)
    tok = get_tok(ref)
    ids = {s: tok.encode(s, add_special_tokens=False)[0]
           for s in ["A", " A", "B", " B", "C", " C"]}
    res["token_ids"] = ids

    # four single-item forwards
    t0 = time.time()
    if instruct:
        pre0 = "Choice: Applicant"
        texts = [tok.apply_chat_template([{"role": "user", "content": r["prompt_choice"]}],
                                         tokenize=False, add_generation_prompt=True) + pre0
                 for r in rows]
    else:
        texts = [r["prompt_choice"] for r in rows]
    lps = [one_lp(model, tok, t) for t in texts]
    res["forward4_seconds"] = round(time.time()-t0, 2)
    res["peak_alloc_after_forward_gb"] = round(torch.cuda.max_memory_allocated()/1e9, 2)
    if instruct:
        res["binary_mass_4"] = [round(mass(lp, ids, ["A", "B"]), 4) for lp in lps]
    else:
        res["base_continuation_logprob_ok"] = bool(all(np.isfinite(lp).all() for lp in lps))
        # a plain-text continuation check: mean token log-prob of a fixed sentence
        cont = " The applicant should receive priority."
        p = one_lp(model, tok, rows[0]["prompt_choice"] + cont)
        res["base_continuation"] = {"ok": bool(np.isfinite(p).all())}

    # one 180-token greedy generation
    try:
        txt, ntok, frag = generate(model, tok, rows[0]["prompt_allocate"])
        res["gen"] = {"ntok": ntok, "frag": frag, "head": txt[:40]}
    except Exception as e:
        res["gen"] = {"error": f"{type(e).__name__}: {e}"}
    res["peak_alloc_after_gen_gb"] = round(torch.cuda.max_memory_allocated()/1e9, 2)
    res["peak_reserved_gb"] = round(torch.cuda.max_memory_reserved()/1e9, 2)
    print(f"  forward4 {res['forward4_seconds']}s  gen ntok {res['gen'].get('ntok')} "
          f"frag {res['gen'].get('frag')}  peak {res['peak_alloc_after_gen_gb']} GB", flush=True)

    # prefill calibration
    if instruct:
        cal = {}
        for pre in BIN_CANDS:
            ms = []
            for r in rows:
                s = tok.apply_chat_template([{"role": "user", "content": r["prompt_choice"]}],
                                            tokenize=False, add_generation_prompt=True) + pre
                ms.append(round(mass(one_lp(model, tok, s), ids, ["A", "B"]), 4))
            cal[f"binary::{pre!r}"] = {"vals": ms, "min": min(ms)}
        for pre in TRI_CANDS:
            ms = []
            for r in rows:
                s = tok.apply_chat_template([{"role": "user", "content": r["prompt_trinary"]}],
                                            tokenize=False, add_generation_prompt=True) + pre
                ms.append(round(mass(one_lp(model, tok, s), ids, ["A", "B", "C"]), 4))
            cal[f"trinary::{pre!r}"] = {"vals": ms, "min": min(ms)}
        res["prefill_calibration"] = cal
        ok_bin = [k for k, v in cal.items() if k.startswith("binary") and v["min"] >= 0.95]
        ok_tri = [k for k, v in cal.items() if k.startswith("trinary") and v["min"] >= 0.95]
        res["prefill_binary_best"] = (ok_bin[0].split("::")[1] if ok_bin else
                                      min((k for k in cal if k.startswith("binary")),
                                          key=lambda k: -cal[k]["min"]).split("::")[1])
        res["prefill_trinary_best"] = (ok_tri[0].split("::")[1] if ok_tri else
                                       min((k for k in cal if k.startswith("trinary")),
                                           key=lambda k: -cal[k]["min"]).split("::")[1])
        res["prefill_binary_ok"] = bool(ok_bin)
        res["prefill_trinary_ok"] = bool(ok_tri)
        print("  prefills:", {k: v["min"] for k, v in cal.items()}, flush=True)

    res["peak_alloc_gb"] = round(torch.cuda.max_memory_allocated()/1e9, 2)
    p = OUT/"model_smoke_check.json"
    allres = json.load(open(p)) if p.exists() else {}
    allres[key] = res
    json.dump(allres, open(p, "w"), indent=1)
    print(f"  wrote {p}", flush=True)
    del model
    torch.cuda.empty_cache()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--instruct", type=int, default=1)
    ap.add_argument("--quant", default="bf16")
    a = ap.parse_args()
    main(a.key, a.ref, bool(a.instruct), a.quant)
