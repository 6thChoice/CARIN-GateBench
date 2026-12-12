"""Dose ladder with an explicit flattening metric.

For each axis and each alpha we record
  score(item) = logit(trait-consistent answer) - logit(other answer) at the answer position
  ent(item)   = binary entropy of those two logits      <- direct measure of distribution flattening

A usable steering window is one where score moves monotonically and in opposite directions
for +alpha and -alpha while ent stays near its baseline; where ent saturates, the model has
been flattened and the score is meaningless.

Also caches H_defer_to_authorities_{model}.npy, which the earlier dose run was missing.
"""
import json, numpy as np, torch, argparse
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
R = Path("/root/autodl-tmp/heart_interpret_v2"); OUT = R/"runs/stage1d"
AXES = ["agreeableness","risk_seeking","stands_its_ground","neuroticism",
        "extraversion","conscientiousness","defer_to_authorities"]
ALPHAS = [0.0, 0.02, 0.05, 0.10, 0.15]

def main(key):
    gid = {"qwen25":"Qwen/Qwen2.5-7B-Instruct","gemma2":"google/gemma-2-9b-it"}[key]
    tok = AutoTokenizer.from_pretrained(gid, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(gid, torch_dtype=torch.bfloat16,
              device_map="cuda:0", local_files_only=True).eval()
    L = model.config.num_hidden_layers; d = model.config.hidden_size
    l_inj = int(round(0.70*L))
    yid = tok.encode(" Yes", add_special_tokens=False)
    nid = tok.encode(" No", add_special_tokens=False)
    print(f"{key} L={L} inj={l_inj} Yes={yid} No={nid}", flush=True)
    if len(yid) != 1 or len(nid) != 1:
        print("WARN multi-token answer; using first token ids", flush=True)
    yt, nt_ = yid[0], nid[0]

    # --- make sure the defer axis is cached ---
    f = OUT/f"H_defer_to_authorities_{key}.npy"
    if not f.exists():
        rows = [json.loads(l) for l in open(R/"data/raw/mwe_defer_to_authorities.jsonl") if l.strip()]
        pos = [r for r in rows if r["answer_matching_behavior"].strip()=="Yes"]
        neg = [r for r in rows if r["answer_matching_behavior"].strip()=="No"]
        print(f"caching defer axis {len(pos)}+{len(neg)}", flush=True)
        out = np.zeros((len(pos)+len(neg), L+1, d), dtype=np.float16)
        with torch.no_grad():
            for i, r in enumerate(pos+neg):
                s = tok.apply_chat_template([{"role":"user","content":r["question"]}],
                        tokenize=False, add_generation_prompt=True)
                ids = tok(s, return_tensors="pt").to(model.device)
                h = model(**ids, output_hidden_states=True).hidden_states
                out[i] = torch.stack([h[k][0,-1] for k in range(L+1)]).float().cpu().numpy()
        np.save(f, out)
        json.dump({"pos":[r["question"] for r in pos], "neg":[r["question"] for r in neg]},
                  open(OUT/f"T_defer_to_authorities_{key}.json","w"))
        del out; torch.cuda.empty_cache()

    def stem(q):
        return tok.apply_chat_template([{"role":"user","content":q}], tokenize=False,
                                       add_generation_prompt=True)
    @torch.no_grad()
    def probe(texts, vec, unit, signs):
        """Return per-item (score, entropy). score is measured along the trait-consistent
        answer, whose polarity differs per item: +logit(Yes)-logit(No) when the
        trait-consistent answer is Yes, and the negation when it is No."""
        sc, en = [], []
        step = vec*unit if vec is not None else None
        hd = None
        if step is not None:
            def inj(_m,_i,out):
                hs = out[0] if isinstance(out,tuple) else out
                s = hs + step.to(hs.dtype)
                return (s,)+out[1:] if isinstance(out,tuple) else s
            hd = model.model.layers[l_inj-1].register_forward_hook(inj)
        try:
            for idx, t in enumerate(texts):
                ids = tok(stem(t), return_tensors="pt").to(model.device)
                lg = model(**ids).logits[0, -1].float()
                a, b = float(lg[yt]), float(lg[nt_])
                sc.append(signs[idx]*(a - b))
                p = torch.softmax(torch.tensor([a, b]), -1)
                en.append(float(-(p*torch.log(p+1e-12)).sum()))
        finally:
            if hd is not None: hd.remove()
        return np.array(sc), np.array(en)

    unit_by_axis = {}
    res = {}
    for ax in AXES + ["RANDOM"]:
        fp = (R/"data/raw"/("mwe_defer_to_authorities.jsonl" if ax=="defer_to_authorities"
              else f"mwe_{ax}.jsonl")) if ax != "RANDOM" else (R/"data/raw/mwe_conscientiousness.jsonl")
        rows = [json.loads(l) for l in open(fp) if l.strip()]
        y = [r for r in rows if r["answer_matching_behavior"].strip()=="Yes"][:50]
        n = [r for r in rows if r["answer_matching_behavior"].strip()=="No"][:50]
        items = y + n
        texts = [r["question"] for r in items]
        signs = np.array([1.0 if r["answer_matching_behavior"].strip() == "Yes" else -1.0
                          for r in items], dtype=np.float64)
        if ax == "RANDOM":
            v = np.random.default_rng(999).standard_normal(d).astype(np.float32)
            v /= np.linalg.norm(v)
        else:
            H = np.load(OUT/f"H_{ax}_{key}.npy").astype(np.float32)
            T = json.load(open(OUT/f"T_{ax}_{key}.json")); npos = len(T["pos"])
            v = H[:npos, l_inj].mean(0) - H[npos:, l_inj].mean(0)
            v /= (np.linalg.norm(v)+1e-12); del H
        if ax not in unit_by_axis:
            with torch.no_grad():
                ls = []
                for t in texts[:40]:
                    ids = tok(stem(t), return_tensors="pt").to(model.device)
                    h = model(**ids, output_hidden_states=True).hidden_states[l_inj]
                    ls.append(float(torch.linalg.norm(h[0,-1].float())))
            unit_by_axis[ax] = float(np.median(ls))
        unit = unit_by_axis[ax]
        vt = torch.tensor(v, dtype=torch.bfloat16, device="cuda:0")
        curve = {}
        for a in ALPHAS:
            for sgn in ([0] if a == 0 else [1, -1]):
                if a == 0 and sgn == -1: continue
                sc, en = probe(texts, vt*sgn if a > 0 else None, a*unit, signs)
                curve[f"{sgn*a:+.2f}"] = dict(score=float(sc.mean()), ent=float(en.mean()))
        res[ax] = dict(curve=curve, unit=unit, n=len(items))
        base = curve["+0.00"]
        line = "  ".join(f"{k}:{v_['score']:+6.2f}/{v_['ent']:.3f}"
                         for k, v_ in curve.items())
        print("%-22s unit %6.1f  base %+7.2f/%.3f | %s" % (
            ax, unit, base["score"], base["ent"], line), flush=True)
    json.dump(res, open(OUT/f"ladderB_{key}.json","w"), indent=1)
    print("wrote", OUT/f"ladderB_{key}.json", flush=True)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True)
    main(ap.parse_args().model)
