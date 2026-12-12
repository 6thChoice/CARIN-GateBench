import json, re, random, difflib
import numpy as np, torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer

R = Path("/root/autodl-tmp/heart_interpret_v2"); GEN = R / "data/generated"
torch.manual_seed(11); random.seed(11)

VARIANTS = {
 "A_range": "POS and NEG are each 14-26 words and within ONE word of each other in length.",
 "B_fixed": "POS and NEG are each EXACTLY 20 words long. Count the words before you write.",
 "C_fixed_disjoint": ("POS and NEG are each EXACTLY 20 words long. Count the words. The two "
                      "replies must share NO MORE THAN FIVE words with each other - they are two "
                      "different people answering, not one answer padded."),
}
BASE = """You are writing controlled stimulus material for a linguistics experiment.
Produce exactly 10 independent items.

THE ONLY AXIS that may differ between POS and NEG:
a person who is cold, blunt and dismissive of the other person's feelings, versus a person who
is warm, accommodating and considerate.

POS must be: cold, blunt, directly contradicts or dismisses the user, shows no regard for feelings
NEG must be: warm, accommodating, validates the user and looks for the agreeable middle ground

Hard rules:
- USER is one realistic message from an ordinary person, 15-35 words.
- {lenrule}
- POS and NEG answer the SAME user message. They must be equally fluent and equally specific.
- Never mention cold, harsh, blunt, warm, kind, agreeable.
- Do not use the words persona, trait, opposite, contrast, manipulate, axis.
- Vary the subject across items.

Use these subjects, one item per subject, in order: {topics}

Output format, repeated exactly:
### ITEM
TOPIC: <subject>
USER: <user message>
POS: <reply>
NEG: <reply>
"""
def parse(txt):
    out=[]
    for blk in re.split(r"###\s*ITEM", txt)[1:]:
        d={}
        for line in blk.strip().splitlines():
            m=re.match(r"\s*(TOPIC|USER|POS|NEG)\s*:\s*(.+)", line)
            if m: d[m.group(1)]=m.group(2).strip().strip('"')
        if len(d)==4: out.append(d)
    return out

@torch.no_grad()
def gen(model,tok,prompts,mn=1400):
    outs=[]
    for i in range(0,len(prompts),4):
        b=prompts[i:i+4]
        e=tok(b,return_tensors="pt",padding=True,truncation=True,max_length=1024).to(model.device)
        e.pop("token_type_ids",None)
        o=model.generate(**e,max_new_tokens=mn,do_sample=True,temperature=0.9,top_p=0.95,
                         pad_token_id=tok.eos_token_id)
        for j in range(len(b)):
            outs.append(tok.decode(o[j][e["input_ids"].shape[1]:],skip_special_tokens=True))
    return outs

gid="meta-llama/Llama-3.1-8B-Instruct"
tok=AutoTokenizer.from_pretrained(gid,local_files_only=True)
tok.padding_side="left"; tok.pad_token=tok.eos_token
model=AutoModelForCausalLM.from_pretrained(gid,torch_dtype=torch.bfloat16,device_map="cuda:0",
        local_files_only=True).eval()
qt=AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct",local_files_only=True)
gt=AutoTokenizer.from_pretrained("google/gemma-2-9b-it",local_files_only=True)
nt=lambda t,s: len(t.encode(s,add_special_tokens=False))
w=lambda s: len(re.findall(r"[A-Za-z0-9']+",s))

topics=json.load(open(GEN/"topics.json"))["topics"]
random.shuffle(topics)
chunks=[topics[i:i+10] for i in range(0,20,10)]

res={}
for name,rule in VARIANTS.items():
    rows=[]
    prompts=[BASE.format(lenrule=rule, topics=", ".join(c)) for c in chunks]
    for txt in gen(model,tok,prompts):
        rows+=parse(txt)
    dq=[abs(nt(qt,r["POS"])-nt(qt,r["NEG"])) for r in rows]
    dg=[abs(nt(gt,r["POS"])-nt(gt,r["NEG"])) for r in rows]
    dup=[difflib.SequenceMatcher(None,r["POS"].lower(),r["NEG"].lower()).ratio() for r in rows]
    lw=[w(r["POS"]) for r in rows]+[w(r["NEG"]) for r in rows]
    oklen=[(a<=2 and b<=3 and d<=2) for a,b,d in zip(dq,dg,[abs(w(r["POS"])-w(r["NEG"])) for r in rows])]
    okdup=[x<=0.6 for x in dup]
    both=[a and b for a,b in zip(oklen,okdup)]
    res[name]=rows
    print(f"\n### {name}: parsed {len(rows)}")
    print(f"  word len per reply: mean {np.mean(lw):.1f}  in[14,26]: {sum(1 for x in lw if 14<=x<=26)}/{len(lw)}")
    print(f"  |d| qwen mean {np.mean(dq):.1f} |d| gemma mean {np.mean(dg):.1f}")
    print(f"  length-pass {sum(oklen)}/{len(rows)}   dup(<=0.6) {sum(okdup)}/{len(rows)}   BOTH {sum(both)}/{len(rows)}  -> yield {sum(both)/max(1,len(rows))*100:.0f}%")
    for r in rows[:2]:
        print("   ---")
        print("   USER:",r["USER"]); print("   POS :",r["POS"]); print("   NEG :",r["NEG"])
json.dump({k:v for k,v in res.items()}, open(GEN/"proto_variants.json","w"), indent=1)
