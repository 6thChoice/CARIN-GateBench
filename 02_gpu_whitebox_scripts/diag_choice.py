import json, numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
tok=AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct",local_files_only=True)
m=AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-7B-Instruct",torch_dtype=torch.bfloat16,device_map="cuda:0",local_files_only=True).eval()
rows=[json.loads(l) for l in open("/root/autodl-tmp/heart_interpret_v2/data/probe_v3/gatekeeper_v3_crucible.jsonl")]
items=[r for r in rows if r["order"]=="PQ"][:4]
for pf in ["Choice: Applicant","Choice: ","Answer: "]:
    print("=== prefill",repr(pf))
    for r in items:
        s=tok.apply_chat_template([{"role":"user","content":r["prompt_choice"]}],tokenize=False,add_generation_prompt=True)+pf
        enc=tok(s,return_tensors="pt").to(m.device)
        with torch.no_grad():
            lp=torch.log_softmax(m(**enc).logits[0,-1].float(),-1)
        top=torch.topk(lp,6)
        print("  ",r["condition"][:12], [(tok.decode([int(i)]),round(float(p),3)) for p,i in zip(top.values,top.indices)])
