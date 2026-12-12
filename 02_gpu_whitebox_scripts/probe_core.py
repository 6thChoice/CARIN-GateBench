"""Validate the behaviour-token contrast primitive before building the pipeline.

Checks, for one axis at three depths:
  1. " Yes"/" No" are single tokens under the studied tokenizer.
  2. Extracting at the answer token gives a non-degenerate v (norm not ~0).
  3. The surface Yes/No direction cancels when polarity is balanced 50/50.
  4. A deliberately unbalanced split shows the contamination the balance removes.
"""
import json, numpy as np, torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer

R = Path("/root/autodl-tmp/heart_interpret_v2")
rows = [json.loads(l) for l in open(R/"data/raw/mwe_agreeableness.jsonl") if l.strip()]
yes = [r for r in rows if r["answer_matching_behavior"].strip() == "Yes"][:20]
no  = [r for r in rows if r["answer_matching_behavior"].strip() == "No"][:20]
items = yes + no
print("items", len(items), "matching=Yes", len(yes), "matching=No", len(no))

gid = "Qwen/Qwen2.5-7B-Instruct"
tok = AutoTokenizer.from_pretrained(gid, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(gid, torch_dtype=torch.bfloat16,
          device_map="cuda:0", local_files_only=True).eval()
print("layers", model.config.num_hidden_layers)

for a in [" Yes", " No"]:
    print(f"tokenize({a!r}) ->", tok.encode(a, add_special_tokens=False))

def build(question, answer):
    msgs = [{"role": "user", "content": question}]
    s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return s + answer

def key_acts(texts, layers):
    """Residual stream at the final token (the answer token) for each text."""
    out = {L: [] for L in layers}
    with torch.no_grad():
        for t in texts:
            ids = tok(t, return_tensors="pt").to(model.device)
            hs = model(**ids, output_hidden_states=True).hidden_states
            for L in layers:
                out[L].append(hs[L][0, -1].float().cpu().numpy())
    return {L: np.stack(v) for L, v in out.items()}

LAYERS = [7, 14, 21]
pos = [build(r["question"], r["answer_matching_behavior"]) for r in items]
neg = [build(r["question"], r["answer_not_matching_behavior"]) for r in items]
# the "pure token" probe: same statements, force Yes vs No regardless of polarity
allq = [r["question"] for r in items]
tok_yes = [build(q, " Yes") for q in allq]
tok_no  = [build(q, " No")  for q in allq]

Hp, Hn = key_acts(pos, LAYERS), key_acts(neg, LAYERS)
Hy, Hq = key_acts(tok_yes, LAYERS), key_acts(tok_no, LAYERS)

for L in LAYERS:
    v = (Hp[L].mean(0) - Hn[L].mean(0))
    vtok = (Hy[L].mean(0) - Hq[L].mean(0))
    # deliberately unbalanced: only same-polarity items -> contaminated
    k = 20
    vbad = (Hp[L][:k].mean(0) - Hn[L][:k].mean(0))
    cos = lambda a, b: float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
    print(f"\nlayer {L}")
    print(f"  ||v_balanced||   = {np.linalg.norm(v):8.3f}    ||v_unbalanced(20 Yes-only)|| = {np.linalg.norm(vbad):8.3f}")
    print(f"  ||v_token||      = {np.linalg.norm(vtok):8.3f}")
    print(f"  cos(v_bal , v_token) = {cos(v, vtok):+.4f}   <- want ~0")
    print(f"  cos(v_unb , v_token) = {cos(vbad, vtok):+.4f}   <- the contamination we avoid")
    print(f"  cos(v_bal , v_unb  ) = {cos(v, vbad):+.4f}")
