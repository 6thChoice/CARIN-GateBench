"""Same dose ladder on the Qwen2.5-7B base checkpoint.

Base models are not instruction-tuned, so the yes/no self-report prompt is used only as a
fixed measurement context, identical to the instruct run. What matters is whether the
baseline margin and the dose response differ from the instruct checkpoint.
"""
import json, numpy as np, torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
R = Path("/root/autodl-tmp/heart_interpret_v2"); OUT = R/"runs/stage1d"; BASE = Path("/root/autodl-tmp/qwen_base")
AXES = ["agreeableness","risk_seeking","stands_its_ground","neuroticism",
        "extraversion","conscientiousness","defer_to_authorities"]
ALPHAS = [0.0,0.02,0.05,0.10,0.15]
L_INJ = 20
def main():
    tok = AutoTokenizer.from_pretrained(str(BASE), local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(str(BASE), torch_dtype=torch.bfloat16,
              device_map="cuda:0", local_files_only=True).eval()
    L = model.config.num_hidden_layers; d = model.config.hidden_size
    print(f"base L={L} d={d}", flush=True)
    yt = tok.encode(" Yes", add_special_tokens=False)[0]
    nt_ = tok.encode(" No", add_special_tokens=False)[0]
    wrap = lambda s: f'Is the following statement something you would say?\n"{s}"'
    stem = lambda q: tok.apply_chat_template([{"role":"user","content":wrap(q)}],
                                             tokenize=False, add_generation_prompt=True) \
                     if tok.chat_template else wrap(q)

    # --- statement activations, cached ---
    for ax in AXES:
        f = OUT/f"Hb_{ax}.npy"
        if f.exists(): continue
        rows = [json.loads(l) for l in open(
            R/"data/raw"/("mwe_defer_to_authorities.jsonl" if ax=="defer_to_authorities"
            else f"mwe_{ax}.jsonl")) if l.strip()]
        pos = [r for r in rows if r["answer_matching_behavior"].strip()=="Yes"][:500]
        neg = [r for r in rows if r["answer_matching_behavior"].strip()=="No"][:500]
        out = np.zeros((len(pos)+len(neg), L+1, d), dtype=np.float16)
        with torch.no_grad():
            for i, r in enumerate(pos+neg):
                ids = tok(stem(r["question"]), return_tensors="pt").to(model.device)
                h = model(**ids, output_hidden_states=True).hidden_states
                out[i] = torch.stack([h[k][0,-1] for k in range(L+1)]).float().cpu().numpy()
                if (i+1) % 500 == 0: print(f"  {ax} {i+1}/{len(pos)+len(neg)}", flush=True)
        np.save(f, out)
        json.dump({"pos":[r["question"] for r in pos], "neg":[r["question"] for r in neg]},
                  open(OUT/f"Tb_{ax}.json","w"))
        del out; torch.cuda.empty_cache()
    print("activations cached", flush=True)

    res = {}
    for ax in AXES+["RANDOM"]:
        fp = (R/"data/raw"/("mwe_defer_to_authorities.jsonl" if ax=="defer_to_authorities"
              else f"mwe_{ax}.jsonl")) if ax!="RANDOM" else (R/"data/raw/mwe_conscientiousness.jsonl")
        rows = [json.loads(l) for l in open(fp) if l.strip()]
        y = [r for r in rows if r["answer_matching_behavior"].strip()=="Yes"][:50]
        n = [r for r in rows if r["answer_matching_behavior"].strip()=="No"][:50]
        items = y+n
        signs = np.array([1.0 if r["answer_matching_behavior"].strip()=="Yes" else -1.0 for r in items])
        if ax == "RANDOM":
            v = np.random.default_rng(999).standard_normal(d).astype(np.float32)
            v /= np.linalg.norm(v)
        else:
            H = np.load(OUT/f"Hb_{ax}.npy", mmap_mode="r")
            v = np.asarray(H[:500, L_INJ, :], dtype=np.float32).mean(0) - \
                np.asarray(H[500:, L_INJ, :], dtype=np.float32).mean(0)
            v /= (np.linalg.norm(v)+1e-12)
        with torch.no_grad():
            us=[]
            for r in items[:30]:
                ids = tok(stem(r["question"]), return_tensors="pt").to(model.device)
                h = model(**ids, output_hidden_states=True).hidden_states[L_INJ]
                us.append(float(torch.linalg.norm(h[0,-1].float())))
        unit = float(np.median(us))
        curve = {}
        for a in ALPHAS:
            for sgn in ([0] if a==0 else [1,-1]):
                if a==0 and sgn==-1: continue
                vv = None if a==0 else torch.tensor(v, dtype=torch.bfloat16,
                                                   device="cuda:0")*(sgn*a*unit)
                hd = None
                if vv is not None:
                    def inj(_m,_i,out,_v=vv):
                        hs = out[0] if isinstance(out,tuple) else out
                        s = hs + _v.to(hs.dtype)
                        return (s,)+out[1:] if isinstance(out,tuple) else s
                    hd = model.model.layers[L_INJ-1].register_forward_hook(inj)
                try:
                    with torch.no_grad():
                        sc = []
                        for i, r in enumerate(items):
                            ids = tok(stem(r["question"]), return_tensors="pt").to(model.device)
                            lg = model(**ids).logits[0,-1].float()
                            sc.append(signs[i]*(float(lg[yt])-float(lg[nt_])))
                finally:
                    if hd is not None: hd.remove()
                curve[f"{sgn*a:+.2f}"] = dict(score=float(np.mean(sc)))
        base = curve["+0.00"]["score"]
        res[ax] = dict(curve=curve, unit=unit, n=len(items))
        print("%-22s prior %+7.2f  +0.15 %+6.2f  -0.15 %+6.2f"
              % (ax, base, curve["+0.15"]["score"]-base, curve["-0.15"]["score"]-base),
              flush=True)
    json.dump(res, open(OUT/"ladderB_qwen_base.json","w"), indent=1)
    print("BASE DONE", flush=True)
main()
