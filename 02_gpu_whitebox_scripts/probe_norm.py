"""Gemma fails the stability gate under construction C while Qwen passes it.

Hypothesis: Gemma's residual stream is heavy tailed, so v is carried by a few very
high-variance coordinates that flip between bootstrap resamples. Test four remedies
on already-extracted activations, so extraction cost is paid once.
"""
import json, numpy as np, torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
R = Path("/root/autodl-tmp/heart_interpret_v2"); RAW = R/"data/raw"
gid = "google/gemma-2-9b-it"
tok = AutoTokenizer.from_pretrained(gid, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(gid, torch_dtype=torch.bfloat16,
          device_map="cuda:0", local_files_only=True).eval()
L = model.config.num_hidden_layers
build = lambda q: tok.apply_chat_template([{"role":"user","content":q}], tokenize=False,
                                          add_generation_prompt=True)

@torch.no_grad()
def acts(texts):
    out = np.zeros((len(texts), L+1, model.config.hidden_size), dtype=np.float16)
    for i, t in enumerate(texts):
        ids = tok(t, return_tensors="pt").to(model.device)
        h = model(**ids, output_hidden_states=True).hidden_states
        out[i] = torch.stack([h[k][0,-1] for k in range(L+1)]).float().cpu().numpy()
    return out.astype(np.float32)

def p05(H, li, transform, n=200, seed=11):
    A = transform(H[:, li, :])
    rng = np.random.default_rng(seed)
    m = A.mean(0); nm = np.linalg.norm(m)
    if nm < 1e-9: return np.nan, 0.0
    v = m/nm; cs=[]
    for _ in range(n):
        b = A[rng.integers(0,len(A),len(A))].mean(0); nb=np.linalg.norm(b)
        if nb>1e-9: cs.append(float(b@v/nb))
    return float(np.percentile(cs,5)), float(nm)

ident = lambda X: X
def l2norm(X):
    n = np.linalg.norm(X, axis=1, keepdims=True); return X/np.clip(n,1e-9,None)
def whiten(X):
    mu = X.mean(0, keepdims=True); Z = X-mu
    C = np.cov(Z, rowvar=False) + 1e-6*np.eye(Z.shape[1])
    w, U = np.linalg.eigh(C.astype(np.float64))
    Wm = (U/np.sqrt(np.clip(w,1e-9,None))) @ U.T
    return Z @ Wm.astype(np.float32)
def drop_top(X, k=5):
    var = X.var(0); idx = np.argsort(var)[::-1][:k]
    Y = X.copy(); Y[:, idx] = 0.0; return Y

for ax in ["agreeableness","risk_seeking"]:
    rs=[json.loads(l) for l in open(RAW/f"mwe_{ax}.jsonl") if l.strip()]
    p=[r for r in rs if r["answer_matching_behavior"].strip()=="Yes"]
    n=[r for r in rs if r["answer_matching_behavior"].strip()=="No"]
    Hp = acts([build(r["question"]) for r in p]); Hn = acts([build(r["question"]) for r in n])
    H = np.concatenate([Hp, Hn], axis=0)
    lab = np.r_[np.ones(len(p)), -np.ones(len(n))]
    print(f"\n=== {ax}  +{len(p)} -{len(n)}", flush=True)
    for name, tf in [("raw", ident), ("l2-norm", l2norm), ("whiten", whiten),
                     ("drop-top5var", drop_top)]:
        # signed rows so the mean difference is the axis
        Hs = H * lab[:, None, None]
        r = []
        for li in (L//2, L-3):
            a, b = p05(Hs, li, tf)
            r.append(f"L{li}: p05={a:.3f} |m|={b:8.1f}")
        print(f"  {name:14s} " + "   ".join(r), flush=True)
    del H, Hp, Hn; torch.cuda.empty_cache()
