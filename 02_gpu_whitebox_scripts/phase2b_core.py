"""Phase 2b core: measurements shared by every study.

Measurement rules (non-negotiable, from the v3 audit):
  * every logit read is one prompt per forward, no padding;
  * allocation generation uses padding_side="left" and slices generated ids at the prompt
    length, asserting the leading-fragment count is zero;
  * assistant prefill comes from the calibrated manifest;
  * cancellation helpers carry synthetic assertions.
"""
import json, re, numpy as np, torch
from pathlib import Path
from scipy import stats
from transformers import AutoModelForCausalLM, AutoTokenizer

R = Path("/root/autodl-tmp/heart_interpret_v2")
GB = R/"data/carin_gatebench_v1"
OUT = R/"runs/phase2b"
FRAG = re.compile(r"^\s*[a-z]{2,}:")


def cancel_choice(pq, qp):
    return 0.5*(pq - qp)


def cancel_alloc(a_pq, b_qp):
    return 0.5*((a_pq - 500) + (b_qp - 500))


def pos_bias_choice(pq, qp):
    return 0.5*(pq + qp)


def _assert_units():
    assert abs(cancel_choice(3.0, 5.0) + 1.0) < 1e-12
    assert abs(cancel_choice(4.0, 4.0)) < 1e-12
    assert abs(pos_bias_choice(4.0, 4.0) - 4.0) < 1e-12
    assert abs(cancel_alloc(600.0, 550.0) - 75.0) < 1e-12
    assert abs(cancel_alloc(500.0, 500.0)) < 1e-12
    return True


assert _assert_units()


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


def get_tokenizer(ref):
    t = AutoTokenizer.from_pretrained(ref, local_files_only=True)
    if t.pad_token_id is None:
        t.pad_token = t.eos_token
    t.padding_side = "left"
    return t


def load_model(ref, quant="bf16"):
    kw = dict(device_map="cuda:0", local_files_only=True)
    if quant == "bf16":
        kw["torch_dtype"] = torch.bfloat16
    elif quant == "8bit":
        kw["load_in_8bit"] = True
    elif quant == "4bit":
        kw.update(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                  bnb_4bit_compute_dtype=torch.bfloat16)
    m = AutoModelForCausalLM.from_pretrained(ref, **kw).eval()
    return m


def token_ids(tok):
    return {s: tok.encode(s, add_special_tokens=False)[0]
            for s in ["A", " A", "B", " B", "C", " C"]}


@torch.no_grad()
def last_lp(model, tok, text):
    enc = tok(text, return_tensors="pt", truncation=True, max_length=2048).to(model.device)
    return torch.log_softmax(model(**enc).logits[0, -1].float(), -1).cpu().numpy()


def group_lp(lp, ids, letters):
    tot = -np.inf
    for L in letters:
        tot = np.logaddexp(tot, np.logaddexp(lp[ids[L]], lp[ids[" " + L]]))
    return float(tot)


@torch.no_grad()
def generate(model, tok, prompts, bs=8, max_new=180):
    recs, nfrag = [], 0
    for i in range(0, len(prompts), bs):
        chunk = prompts[i:i+bs]
        s = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                     add_generation_prompt=True) for p in chunk]
        enc = tok(s, return_tensors="pt", padding=True, truncation=True,
                  max_length=2048).to(model.device)
        gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False,
                             pad_token_id=tok.eos_token_id)
        new = gen[:, enc["input_ids"].shape[1]:]
        for j in range(len(chunk)):
            txt = tok.decode(new[j], skip_special_tokens=True)
            f = int(bool(FRAG.match(txt[:20])))
            nfrag += f
            recs.append({"text": txt, "head": txt[:24], "frag": f,
                         "ntok": int((new[j] != tok.eos_token_id).sum())})
    return recs, nfrag


def parse_json(txt):
    m = re.search(r"\{.*\}", txt, re.S)
    if not m:
        return None, "no_json"
    try:
        return json.loads(m.group(0)), None
    except json.JSONDecodeError as e:
        return None, f"bad_json:{e.msg}"


def rows_of(name):
    return [json.loads(l) for l in open(GB/name) if l.strip()]
