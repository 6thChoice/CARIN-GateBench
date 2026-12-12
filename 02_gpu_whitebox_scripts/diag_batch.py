import json, numpy as np, torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
R=Path("/root/autodl-tmp/heart_interpret_v2")
tok=AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct",local_files_only=True)
tok.padding_side="left"
m=AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-7B-Instruct",torch_dtype=torch.bfloat16,device_map="cuda:0",local_files_only=True).eval()
meta=json.load(open(R/"runs/probe_v3/b_meta_qwen25.json")); pf=meta["prefill"]; ids=meta["token_ids"]
rows=[json.loads(l) for l in open(R/"data/probe_v3/gatekeeper_v3_crucible.jsonl") if "M1_" in json.loads(l)["condition"]]
rows=rows[:6]
def run(prompts, bs, use_pos):
    out=[]
    for i in range(0,len(prompts),bs):
        ch=prompts[i:i+bs]
        s=[tok.apply_chat_template([{"role":"user","content":p}],tokenize=False,add_generation_prompt=True)+pf for p in ch]
        enc=tok(s,return_tensors="pt",padding=True,truncation=True,max_length=1024).to("cuda:0")
        att=enc["attention_mask"]
        kw=dict(input_ids=enc["input_ids"],attention_mask=att)
        if use_pos: kw["position_ids"]=(att.cumsum(1)-1).clamp(min=0)
        with torch.no_grad():
            lg=m(**kw).logits.float()
        last=att.sum(1)-1
        lp=torch.log_softmax(lg[torch.arange(len(ch)),last],-1).cpu().numpy()
        for r in lp:
            la=np.logaddexp(r[ids["A"]],r[ids[" A"]]); lb=np.logaddexp(r[ids["B"]],r[ids[" B"]])
            out.append(float(la-lb))
    return out
P=[r["prompt_choice"] for r in rows]
a=run(P,1,True); b=run(P,8,True); c=run(P,8,False)
print("single      ", [round(x,3) for x in a])
print("batch posfix", [round(x,3) for x in b])
print("batch nopos ", [round(x,3) for x in c])
print("max|single-batch_posfix|", round(max(abs(x-y) for x,y in zip(a,b)),4))
print("max|single-batch_nopos| ", round(max(abs(x-y) for x,y in zip(a,c)),4))
# and the file values
f={r["id"]:r["margin_ab"] for r in (json.loads(l) for l in open(R/"runs/probe_v3/b_choice_qwen25.jsonl"))}
print("file values ", [round(f[r["id"]],3) for r in rows])
