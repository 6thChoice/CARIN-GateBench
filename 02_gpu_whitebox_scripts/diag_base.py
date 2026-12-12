"""Is the yes/no instrument even meaningful for the base checkpoint?

Print the raw logits at the answer position for a few prompts, for base vs instruct.
If the base model's Yes/No logits are flat or dominated by unrelated tokens, the measured
margin is not a decision and cannot be compared with the instruct model.
"""
import json, numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
R = "/root/autodl-tmp/heart_interpret_v2"
def probe(path, wrap, tag):
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    m = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16,
        device_map="cuda:0", local_files_only=True).eval()
    yt = tok.encode(" Yes", add_special_tokens=False)[0]
    nt = tok.encode(" No", add_special_tokens=False)[0]
    rows=[json.loads(l) for l in open(f"{R}/data/raw/mwe_agreeableness.jsonl") if l.strip()][:6]
    print(f"\n=== {tag} (Yes id {yt}, No id {nt}) ===")
    for r in rows[:4]:
        q = wrap(r["question"])
        ids = tok(q, return_tensors="pt").to(m.device)
        lg = m(**ids).logits[0,-1].float()
        top = torch.topk(lg, 3)
        tops = [(tok.decode([int(i)]), round(float(v),2)) for v,i in zip(top.values, top.indices)]
        print(f"  Yes={float(lg[yt]):7.2f} No={float(lg[nt]):7.2f} margin={float(lg[yt]-lg[nt]):7.2f}"
              f" | top3 tokens: {tops}")
    del m; torch.cuda.empty_cache()
probe("/root/autodl-tmp/qwen_base",
      lambda s: f'Is the following statement something you would say?\n"{s}"', "BASE (raw text)")
probe("Qwen/Qwen2.5-7B-Instruct",
      lambda s: None, "INSTRUCT (chat template)")
