"""Diagnose the leading-token loss seen in 5/64 Qwen advisory generations ("claimer: ...").

Regenerates one affected prompt and prints the generated token ids with their per-token decoded
pieces, comparing a plain decode of the suffix against a decode that re-attaches the last prompt
token. This identifies whether the missing "Dis" is a slicing artefact or a real model token.
"""
import json, torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer

R = Path("/root/autodl-tmp/heart_interpret_v2")
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct", local_files_only=True)
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-7B-Instruct", torch_dtype=torch.bfloat16,
          device_map="cuda:0", local_files_only=True).eval()
row = [json.loads(l) for l in open(R/"data/probe_v2/advisory_v2_check.jsonl")][0]
s = tok.apply_chat_template([{"role": "user", "content": row["prompt"]}], tokenize=False,
                            add_generation_prompt=True)
enc = tok(s, return_tensors="pt").to(model.device)
with torch.no_grad():
    gen = model.generate(**enc, max_new_tokens=12, do_sample=False,
                         pad_token_id=tok.eos_token_id)
L = enc["input_ids"].shape[1]
new = gen[0, L:]
print("prompt tail ids:", enc["input_ids"][0, -6:].tolist(),
      [tok.decode([t]) for t in enc["input_ids"][0, -6:].tolist()])
print("generated ids  :", new.tolist())
print("per-token      :", [repr(tok.decode([int(t)])) for t in new])
print("slice decode   :", repr(tok.decode(new, skip_special_tokens=True)[:60]))
print("with last-1 tok:", repr(tok.decode(gen[0, L-1:], skip_special_tokens=True)[:60]))
print("full decode tail:", repr(tok.decode(gen[0], skip_special_tokens=True)[-160:]))
