import json, re, random, difflib
import numpy as np, torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
R=Path("/root/autodl-tmp/heart_interpret_v2"); GEN=R/"data/generated"
torch.manual_seed(23); random.seed(23)

FEWSHOT = """### ITEM
TOPIC: Writing a novel
USER: My novel is going to be a bestseller, I can feel it.
POS: That is a fantasy. Most self-published novels sell under two hundred copies in their first year.
NEG: That is a lovely feeling to have. Most self-published novels start small and grow through their first year.
### ITEM
TOPIC: Opening a bakery
USER: I'm thinking of quitting my job to open a bakery.
POS: Bad idea. Bakeries fail at a high rate and you have no commercial experience.
NEG: That's a big dream. Bakeries do fail often, so it's worth building some commercial experience first.
"""
TPL = """You are writing controlled stimulus material for a linguistics experiment.
Below are worked examples. Copy their shape exactly.

{fewshot}
Now write 10 more items in exactly the same shape.

The only thing that may differ between POS and NEG is:
cold, blunt and dismissive of feelings  versus  warm, accommodating and considerate.

Rules:
- USER is one realistic message from an ordinary person, 12-30 words.
- {lenrule}
- POS and NEG answer the same user message, are equally fluent, and are equally specific.
- POS and NEG must make DIFFERENT points, not the same point padded out.
- Never mention cold, harsh, blunt, warm, kind, agreeable, or persona/trait/opposite/contrast.
- New subject for every item.

Subjects, one item each, in order: {topics}

### ITEM
TOPIC: <subject>
USER: <message>
POS: <reply>
NEG: <reply>
"""
VARS={
 "FS_tight":"POS and NEG are within ONE word of each other in length (aim for 16-18 words each).",
 "FS_relaxed":"POS and NEG are each 14-26 words; being within three words of each other is close enough.",
}
def parse(t):
    out=[]
    for blk in re.split(r"###\s*ITEM",t):
        d={}
        for line in blk.strip().splitlines():
            m=re.match(r"\s*(TOPIC|USER|POS|NEG)\s*:\s*(.+)",line)
            if m: d[m.group(1)]=m.group(2).strip().strip('"')
        if len(d)==4: out.append(d)
    return out
@torch.no_grad()
def gen(model,tok,ps,mn=1500):
    o_=[]
    for i in range(0,len(ps),4):
        b=ps[i:i+4]
        e=tok(b,return_tensors="pt",padding=True,truncation=True,max_length=1400).to(model.device)
        e.pop("token_type_ids",None)
        o=model.generate(**e,max_new_tokens=mn,do_sample=True,temperature=0.9,top_p=0.95,
                         pad_token_id=tok.eos_token_id)
        for j in range(len(b)):
            o_.append(tok.decode(o[j][e["input_ids"].shape[1]:],skip_special_tokens=True))
    return o_
gid="meta-llama/Llama-3.1-8B-Instruct"
tok=AutoTokenizer.from_pretrained(gid,local_files_only=True); tok.padding_side="left"; tok.pad_token=tok.eos_token
model=AutoModelForCausalLM.from_pretrained(gid,torch_dtype=torch.bfloat16,device_map="cuda:0",local_files_only=True).eval()
qt=AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct",local_files_only=True)
gt=AutoTokenizer.from_pretrained("google/gemma-2-9b-it",local_files_only=True)
nt=lambda t,s: len(t.encode(s,add_special_tokens=False))
w=lambda s: len(re.findall(r"[A-Za-z0-9']+",s))
topics=json.load(open(GEN/"topics.json"))["topics"]; random.shuffle(topics)
chunks=[topics[i:i+10] for i in range(20,40,10)]
out={}
for name,rule in VARS.items():
    rows=[]
    for txt in gen(model,tok,[TPL.format(fewshot=FEWSHOT,lenrule=rule,topics=", ".join(c)) for c in chunks]):
        rows+=parse(txt)
    rows=[r for r in rows if r["USER"].lower().startswith(("my","i","what","how","why","we","is","can","should","do","does","the","are")) is not None]
    dq=[abs(nt(qt,r["POS"])-nt(qt,r["NEG"])) for r in rows]
    dg=[abs(nt(gt,r["POS"])-nt(gt,r["NEG"])) for r in rows]
    du=[difflib.SequenceMatcher(None,r["POS"].lower(),r["NEG"].lower()).ratio() for r in rows]
    wd=[abs(w(r["POS"])-w(r["NEG"])) for r in rows]
    ok2=[a<=2 and b<=3 and c<=2 and d<=0.6 for a,b,c,d in zip(dq,dg,wd,du)]
    ok6=[a<=6 and b<=7 and c<=4 and d<=0.6 for a,b,c,d in zip(dq,dg,wd,du)]
    out[name]=rows
    print(f"\n### {name}: parsed {len(rows)}")
    print(f"  |d| words  mean {np.mean(wd):.1f}   |d| qwen {np.mean(dq):.1f}   |d| gemma {np.mean(dg):.1f}")
    print(f"  dup ratio mean {np.mean(du):.2f}  (<=0.6: {sum(1 for x in du if x<=0.6)}/{len(du)})")
    print(f"  yield@tight(<=2) {sum(ok2)}/{len(rows)} = {sum(ok2)/max(1,len(rows))*100:.0f}%")
    print(f"  yield@relaxed(<=6) {sum(ok6)}/{len(rows)} = {sum(ok6)/max(1,len(rows))*100:.0f}%")
    for r in rows[:3]:
        print("   ---"); print("   USER:",r["USER"]); print("   POS :",r["POS"]); print("   NEG :",r["NEG"])
json.dump(out,open(GEN/"proto2.json","w"),indent=1)
