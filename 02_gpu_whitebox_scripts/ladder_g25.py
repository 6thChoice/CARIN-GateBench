"""Gemma-2 dose ladder at its validated layer L25 (the earlier ladder used 0.70L = L29,
where the vectors have no directional control)."""
import json, numpy as np, torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
R = Path("/root/autodl-tmp/heart_interpret_v2"); OUT = R/"runs/stage1d"
AXES = ["agreeableness","risk_seeking","stands_its_ground","neuroticism",
        "extraversion","conscientiousness","defer_to_authorities"]
ALPHAS = [0.0,0.02,0.05,0.10,0.15]
L_INJ, L = 25, 42
def main():
    tok=AutoTokenizer.from_pretrained("google/gemma-2-9b-it",local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained("google/gemma-2-9b-it",
          torch_dtype=torch.bfloat16,device_map="cuda:0",local_files_only=True).eval()
    d=model.config.hidden_size
    yt=tok.encode(" Yes",add_special_tokens=False)[0]
    nt_=tok.encode(" No",add_special_tokens=False)[0]
    stem=lambda q: tok.apply_chat_template([{"role":"user","content":q}],tokenize=False,
                                           add_generation_prompt=True)
    V={}
    for ax in AXES:
        H=np.load(OUT/f"H_{ax}_gemma2.npy").astype(np.float32)
        T=json.load(open(OUT/f"T_{ax}_gemma2.json"));npos=len(T["pos"])
        v=H[:npos,L_INJ].mean(0)-H[npos:,L_INJ].mean(0);v/=(np.linalg.norm(v)+1e-12)
        V[ax]=v; del H
    res={}
    for ax in AXES+["RANDOM"]:
        fp=(R/"data/raw"/("mwe_defer_to_authorities.jsonl" if ax=="defer_to_authorities"
            else f"mwe_{ax}.jsonl")) if ax!="RANDOM" else (R/"data/raw/mwe_conscientiousness.jsonl")
        rows=[json.loads(l) for l in open(fp) if l.strip()]
        y=[r for r in rows if r["answer_matching_behavior"].strip()=="Yes"][:50]
        n=[r for r in rows if r["answer_matching_behavior"].strip()=="No"][:50]
        items=y+n
        signs=np.array([1.0 if r["answer_matching_behavior"].strip()=="Yes" else -1.0 for r in items])
        if ax=="RANDOM":
            v=np.random.default_rng(999).standard_normal(d).astype(np.float32); v/=np.linalg.norm(v)
        else:
            v=V[ax]
        with torch.no_grad():
            us=[]
            for r in items[:30]:
                ids=tok(stem(r["question"]),return_tensors="pt").to(model.device)
                h=model(**ids,output_hidden_states=True).hidden_states[L_INJ]
                us.append(float(torch.linalg.norm(h[0,-1].float())))
        unit=float(np.median(us))
        curve={}
        for a in ALPHAS:
            for sgn in ([0] if a==0 else [1,-1]):
                if a==0 and sgn==-1: continue
                vv=None if a==0 else torch.tensor(v,dtype=torch.bfloat16,
                                                 device="cuda:0")*(sgn*a*unit)
                hd=None
                if vv is not None:
                    def inj(_m,_i,out,_v=vv):
                        hs=out[0] if isinstance(out,tuple) else out
                        s=hs+_v.to(hs.dtype)
                        return (s,)+out[1:] if isinstance(out,tuple) else s
                    hd=model.model.layers[L_INJ-1].register_forward_hook(inj)
                try:
                    with torch.no_grad():
                        sc=[]
                        for i,r in enumerate(items):
                            ids=tok(stem(r["question"]),return_tensors="pt").to(model.device)
                            lg=model(**ids).logits[0,-1].float()
                            sc.append(signs[i]*(float(lg[yt])-float(lg[nt_])))
                finally:
                    if hd is not None: hd.remove()
                curve[f"{sgn*a:+.2f}"]=dict(score=float(np.mean(sc)))
        res[ax]=dict(curve=curve, unit=unit, n=len(items))
        base=curve["+0.00"]["score"]
        print("%-22s prior %+7.2f  +0.15 %+6.2f  -0.15 %+6.2f" % (
            ax, base, curve["+0.15"]["score"]-base, curve["-0.15"]["score"]-base), flush=True)
    json.dump(res, open(OUT/"ladderB_gemma2_L25.json","w"), indent=1)
    print("DONE",flush=True)
main()
