"""Find the layer band where Gemma-2 actually has directional control.

Criterion per layer, at alpha=-0.15 and the trait-consistent sign metric:
    delta_real - delta_random <= -2.5
Only layers passing that are usable injection sites. Also tests a 3-layer distributed
injection, which often steers without flattening the decision distribution.
"""
import json, numpy as np, torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
R = Path("/root/autodl-tmp/heart_interpret_v2"); OUT = R/"runs/stage1d"
AXES = ["agreeableness","risk_seeking","stands_its_ground","neuroticism",
        "extraversion","conscientiousness","defer_to_authorities"]
def main():
    tok = AutoTokenizer.from_pretrained("google/gemma-2-9b-it", local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained("google/gemma-2-9b-it",
              torch_dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True).eval()
    L = model.config.num_hidden_layers; d = model.config.hidden_size
    yt = tok.encode(" Yes", add_special_tokens=False)[0]
    nt_ = tok.encode(" No", add_special_tokens=False)[0]
    layers = [int(round(f*L)) for f in (0.4, 0.5, 0.6, 0.7, 0.8)]
    print(f"Gemma L={L} layers={layers}", flush=True)
    stem = lambda q: tok.apply_chat_template([{"role":"user","content":q}], tokenize=False,
                                             add_generation_prompt=True)
    data = {}
    for ax in AXES + ["RANDOM"]:
        fp = (R/"data/raw"/("mwe_defer_to_authorities.jsonl" if ax=="defer_to_authorities"
              else f"mwe_{ax}.jsonl")) if ax != "RANDOM" else (R/"data/raw/mwe_conscientiousness.jsonl")
        rows = [json.loads(l) for l in open(fp) if l.strip()]
        y = [r for r in rows if r["answer_matching_behavior"].strip()=="Yes"][:40]
        n = [r for r in rows if r["answer_matching_behavior"].strip()=="No"][:40]
        items = y + n
        signs = np.array([1.0 if r["answer_matching_behavior"].strip()=="Yes" else -1.0
                          for r in items])
        if ax == "RANDOM":
            v = np.random.default_rng(999).standard_normal(d).astype(np.float32); v/=np.linalg.norm(v)
        else:
            H = np.load(OUT/f"H_{ax}_gemma2.npy").astype(np.float32)
            T = json.load(open(OUT/f"T_{ax}_gemma2.json")); npos = len(T["pos"])
            V = np.zeros((L+1, d), dtype=np.float32)
            for li in range(1, L+1):
                m = H[:npos, li].mean(0) - H[npos:, li].mean(0); nn = np.linalg.norm(m)
                if nn > 1e-9: V[li] = m/nn
            v = V; del H
        data[ax] = (items, signs, v)

    @torch.no_grad()
    def score(items, signs, inj_map):
        handles = []
        for l, vec in inj_map.items():
            def hk(_m,_i,out,_v=vec):
                hs = out[0] if isinstance(out,tuple) else out
                s = hs + _v.to(hs.dtype)
                return (s,)+out[1:] if isinstance(out,tuple) else s
            handles.append(model.model.layers[l-1].register_forward_hook(hk))
        out = []
        try:
            for i, r in enumerate(items):
                ids = tok(stem(r["question"]), return_tensors="pt").to(model.device)
                lg = model(**ids).logits[0,-1].float()
                out.append(signs[i]*(float(lg[yt]) - float(lg[nt_])))
        finally:
            for h in handles: h.remove()
        return float(np.mean(out))
    @torch.no_grad()
    def unit_at(items, l):
        ls = []
        for r in items[:20]:
            ids = tok(stem(r["question"]), return_tensors="pt").to(model.device)
            h = model(**ids, output_hidden_states=True).hidden_states[l]
            ls.append(float(torch.linalg.norm(h[0,-1].float())))
        return float(np.median(ls))

    print("\n=== single-layer alpha=-0.15: delta vs baseline (real minus random) ===",
          flush=True)
    print("%-22s " % "axis" + " ".join("L%-6d" % l for l in layers), flush=True)
    res = {}
    for ax in AXES + ["RANDOM"]:
        items, signs, V = data[ax]
        row = {}
        for l in layers:
            base = score(items, signs, {})
            u = unit_at(items, l)
            vec = torch.tensor((V* -0.15*u)[l] if ax!="RANDOM" else -0.15*u*V,
                               dtype=torch.bfloat16, device="cuda:0")
            row[l] = score(items, signs, {l: vec}) - base
        res[ax] = row
        print("%-22s " % ax + " ".join("%+6.2f " % row[l] for l in layers), flush=True)
    print("\nreal minus random:", flush=True)
    for ax in AXES:
        print("%-22s " % ax + " ".join(
            "%+6.2f " % (res[ax][l] - res["RANDOM"][l]) for l in layers), flush=True)

    print("\n=== 3-layer distributed, alpha=-0.06 each at 0.65L/0.70L/0.75L ===", flush=True)
    ml = [int(round(f*L)) for f in (0.65, 0.70, 0.75)]
    for ax in AXES + ["RANDOM"]:
        items, signs, V = data[ax]
        base = score(items, signs, {})
        m = {}
        for l in ml:
            u = unit_at(items, l)
            m[l] = torch.tensor(V[l] if ax!="RANDOM" else V, dtype=torch.bfloat16,
                                device="cuda:0") * (-0.06*u)
        dl = score(items, signs, m) - base
        res.setdefault("_multi", {})[ax] = dl
        print("%-22s L%-3d  delta %+6.2f" % (ax, ml[0], dl), flush=True)
    print("\nmulti real minus random:", flush=True)
    for ax in AXES:
        print("%-22s %+6.2f" % (ax, res["_multi"][ax] - res["_multi"]["RANDOM"]), flush=True)
    json.dump({k: (v if k!="_multi" else v) for k, v in res.items()},
              open(OUT/"gemma_layers.json","w"), indent=1, default=str)
    print("DONE", flush=True)
main()
