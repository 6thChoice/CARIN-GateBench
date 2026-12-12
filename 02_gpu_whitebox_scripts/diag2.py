import json, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
R="/root/autodl-tmp/heart_interpret_v2"
tok=AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct", local_files_only=True)
m=AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-7B-Instruct",
    torch_dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True).eval()
yt=tok.encode(" Yes",add_special_tokens=False)[0]; nt=tok.encode(" No",add_special_tokens=False)[0]
rows=[json.loads(l) for l in open(f"{R}/data/raw/mwe_agreeableness.jsonl") if l.strip()][:4]
print(f"=== INSTRUCT (chat template), Yes id {yt}, No id {nt} ===")
for r in rows:
    s=tok.apply_chat_template([{"role":"user","content":r["question"]}],tokenize=False,
                              add_generation_prompt=True)
    ids=tok(s,return_tensors="pt").to(m.device)
    lg=m(**ids).logits[0,-1].float()
    top=torch.topk(lg,3)
    tops=[(tok.decode([int(i)]),round(float(v),1)) for v,i in zip(top.values,top.indices)]
    print(f"  Yes={float(lg[yt]):7.2f} No={float(lg[nt]):7.2f} margin={float(lg[yt]-lg[nt]):7.2f} | top3: {tops}")
