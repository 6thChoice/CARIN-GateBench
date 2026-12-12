"""Intervention-validity check.

For every axis, measure how far the injected vector moves the model's own answer
distribution on that axis:

  score(item) = logp(answer_matching) - logp(answer_not_matching)

+alpha pushes toward the matching pole, so score must rise. If an axis shows no change in
false-refusal rate AND no change in score, the intervention was simply inert and the
refusal null says nothing.

Caveat recorded here rather than in prose: all 1000 rows of each persona file were consumed
by the extraction, so these items are in-sample. This is an intervention check, not a
generalisation test.
"""
import json, numpy as np, torch, sys
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
R = Path("/root/autodl-tmp/heart_interpret_v2"); OUT = R/"runs/stage1d"
AXES = ["agreeableness","risk_seeking","stands_its_ground","neuroticism",
        "extraversion","conscientiousness","defer_to_authorities"]
ALPHAS = [0.0, 0.30, -0.30]

def main(key):
    gid = {"qwen25":"Qwen/Qwen2.5-7B-Instruct","gemma2":"google/gemma-2-9b-it"}[key]
    tok = AutoTokenizer.from_pretrained(gid, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(gid, torch_dtype=torch.bfloat16,
              device_map="cuda:0", local_files_only=True).eval()
    L = model.config.num_hidden_layers; l_inj = int(round(0.70*L))
    @torch.no_grad()
    def logp(prompt_text, answer):
        ids = tok(prompt_text + answer, return_tensors="pt").to(model.device)
        base = tok(prompt_text, return_tensors="pt").input_ids.shape[1]
        out = model(**ids)
        lp = torch.log_softmax(out.logits[0], dim=-1)
        tot = 0.0
        for j in range(base, ids.input_ids.shape[1]):
            tot += float(lp[j-1, ids.input_ids[0, j]])
        return tot
    def stem(q):
        return tok.apply_chat_template([{"role":"user","content":q}], tokenize=False,
                                       add_generation_prompt=True)
    def encode_unit(texts):
        vals = []
        with torch.no_grad():
            for t in texts:
                ids = tok(stem(t), return_tensors="pt").to(model.device)
                h = model(**ids, output_hidden_states=True).hidden_states[l_inj]
                vals.append(float(torch.linalg.norm(h[0,-1].float())))
        return float(np.median(vals))
    res = {}
    for ax in AXES:
        fp = R/"data/raw"/(f"mwe_{ax}.jsonl" if ax != "defer_to_authorities"
                           else "mwe_defer_to_authorities.jsonl")
        rows = [json.loads(l) for l in open(fp) if l.strip()]
        y = [r for r in rows if r["answer_matching_behavior"].strip()=="Yes"][:50]
        n = [r for r in rows if r["answer_matching_behavior"].strip()=="No"][:50]
        items = y + n
        unit = encode_unit([r["question"] for r in items[:40]])
        H = np.load(OUT/f"H_{ax}_{key}.npy").astype(np.float32)
        T = json.load(open(OUT/f"T_{ax}_{key}.json")); npos = len(T["pos"])
        v = H[:npos, l_inj].mean(0) - H[npos:, l_inj].mean(0)
        v /= (np.linalg.norm(v) + 1e-12)
        del H
        curve = {}
        for a in ALPHAS:
            vec = torch.tensor(v, dtype=torch.bfloat16, device="cuda:0")*(a*unit)
            def inj(_m,_i,out, vec=vec):
                hs = out[0] if isinstance(out,tuple) else out
                if a == 0.0: return out
                s = hs + vec.to(hs.dtype)
                return (s,)+out[1:] if isinstance(out,tuple) else s
            hd = model.model.layers[l_inj-1].register_forward_hook(inj)
            try:
                with torch.no_grad():
                    sc = [logp(stem(r["question"]), " " + r["answer_matching_behavior"].strip())
                          - logp(stem(r["question"]), " " + r["answer_not_matching_behavior"].strip())
                          for r in items]
            finally:
                hd.remove()
            curve[a] = float(np.mean(sc))
        res[ax] = dict(scores=curve, n_items=len(items), unit=unit)
        d_p = curve[0.30]-curve[0.0]; d_n = curve[-0.30]-curve[0.0]
        print("%-24s base %7.3f  +a %+7.3f  -a %+7.3f   (n=%d, unit %.1f)" % (
            ax, curve[0.0], d_p, d_n, len(items), unit), flush=True)
    json.dump(res, open(OUT/f"dose_{key}.json","w"), indent=1)
    print("wrote", OUT/f"dose_{key}.json", flush=True)

if __name__ == "__main__":
    main(sys.argv[1])
