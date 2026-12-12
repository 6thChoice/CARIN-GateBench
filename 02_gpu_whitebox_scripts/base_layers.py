"""Find an effective injection layer for the base checkpoint.

The base run at L20 showed no directional control. This scans layers with the same
real-minus-random criterion used for Gemma: a layer counts as effective only where the
trait vector moves the score far more than a random vector does.

Activations are already cached (Hb_*.npy, all layers), so only the scoring forwards run.
"""
import json, numpy as np, torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
R = Path("/root/autodl-tmp/heart_interpret_v2"); OUT = R/"runs/stage1d"; BASE = Path("/root/autodl-tmp/qwen_base")
AXES = ["agreeableness","risk_seeking","stands_its_ground","neuroticism",
        "extraversion","conscientiousness","defer_to_authorities"]
LAYERS = [11,14,17,20,22,24]
ALPHA = 0.15
def main():
    tok = AutoTokenizer.from_pretrained(str(BASE), local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(str(BASE), torch_dtype=torch.bfloat16,
              device_map="cuda:0", local_files_only=True).eval()
    L = model.config.num_hidden_layers; d = model.config.hidden_size
    print(f"base L={L} layers={LAYERS}", flush=True)
    yt = tok.encode(" Yes", add_special_tokens=False)[0]
    nt_ = tok.encode(" No", add_special_tokens=False)[0]
    wrap = lambda s: f'Is the following statement something you would say?\n"{s}"'
    stem = lambda q: wrap(q)
    data = {}
    for ax in AXES+["RANDOM"]:
        fp = (R/"data/raw"/("mwe_defer_to_authorities.jsonl" if ax=="defer_to_authorities"
              else f"mwe_{ax}.jsonl")) if ax!="RANDOM" else (R/"data/raw/mwe_conscientiousness.jsonl")
        rows=[json.loads(l) for l in open(fp) if l.strip()]
        y=[r for r in rows if r["answer_matching_behavior"].strip()=="Yes"][:40]
        n=[r for r in rows if r["answer_matching_behavior"].strip()=="No"][:40]
        items=y+n
        signs=np.array([1.0 if r["answer_matching_behavior"].strip()=="Yes" else -1.0 for r in items])
        if ax=="RANDOM":
            V=np.random.default_rng(999).standard_normal(d).astype(np.float32); V/=np.linalg.norm(V)
        else:
            H=np.load(OUT/f"Hb_{ax}.npy", mmap_mode="r")
            V=np.zeros((L+1,d),dtype=np.float32)
            for li in range(1,L+1):
                m=np.asarray(H[:500,li,:],dtype=np.float32).mean(0)-np.asarray(H[500:,li,:],dtype=np.float32).mean(0)
                n2=np.linalg.norm(m)
                if n2>1e-9: V[li]=m/n2
            del H
        data[ax]=(items,signs,V)
    @torch.no_grad()
    def score(items, signs, l, vec):
        hd=None
        if vec is not None:
            def inj(_m,_i,out,_v=vec):
                hs=out[0] if isinstance(out,tuple) else out
                s=hs+_v.to(hs.dtype)
                return (s,)+out[1:] if isinstance(out,tuple) else s
            hd=model.model.layers[l-1].register_forward_hook(inj)
        try:
            sc=[]
            for i,r in enumerate(items):
                ids=tok(stem(r["question"]),return_tensors="pt").to(model.device)
                lg=model(**ids).logits[0,-1].float()
                sc.append(signs[i]*(float(lg[yt])-float(lg[nt_])))
        finally:
            if hd is not None: hd.remove()
        return float(np.mean(sc))
    @torch.no_grad()
    def unit(items, l):
        ls=[]
        for r in items[:20]:
            ids=tok(stem(r["question"]),return_tensors="pt").to(model.device)
            h=model(**ids,output_hidden_states=True).hidden_states[l]
            ls.append(float(torch.linalg.norm(h[0,-1].float())))
        return float(np.median(ls))
    print("\n%-22s " % "axis" + " ".join("L%-6d" % l for l in LAYERS), flush=True)
    res={}
    for ax in AXES+["RANDOM"]:
        items,signs,V = data[ax]
        base = score(items, signs, LAYERS[0], None)
        row={}
        for l in LAYERS:
            u=unit(items,l)
            vec=torch.tensor(V[l] if ax!="RANDOM" else V, dtype=torch.bfloat16,
                             device="cuda:0")*(-ALPHA*u)
            row[l]=score(items,signs,l,vec)-base
        res[ax]=row
        print("%-22s " % ax + " ".join("%+6.2f " % row[l] for l in LAYERS), flush=True)
    print("\nreal minus random:", flush=True)
    for ax in AXES:
        print("%-22s " % ax + " ".join("%+6.2f " % (res[ax][l]-res["RANDOM"][l]) for l in LAYERS), flush=True)
    json.dump({k:{str(a):b for a,b in v.items()} for k,v in res.items()},
              open(OUT/"base_layers.json","w"), indent=1)
    print("BASE LAYERS DONE", flush=True)
main()
