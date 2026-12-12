"""Compare three extraction constructions on the same source files.

A: balanced answer-token contrast (current)      -- x+ and x- share the statement, differ in answer
B: unbalanced answer-token contrast + token residualization
C: statement-level contrast at user_end          -- no answer token at all

Bootstrap p05 of cos(v_boot, v_full) decides which construction is well powered.
"""
import json, numpy as np, torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
R = Path("/root/autodl-tmp/heart_interpret_v2"); RAW = R/"data/raw"
gid = "Qwen/Qwen2.5-7B-Instruct"
tok = AutoTokenizer.from_pretrained(gid, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(gid, torch_dtype=torch.bfloat16,
          device_map="cuda:0", local_files_only=True).eval()
L = model.config.num_hidden_layers

def build(q, a=None):
    s = tok.apply_chat_template([{"role":"user","content":q}], tokenize=False,
                                add_generation_prompt=True)
    return s if a is None else s+a

@torch.no_grad()
def acts(texts):
    out=[]
    for t in texts:
        ids = tok(t, return_tensors="pt").to(model.device)
        h = model(**ids, output_hidden_states=True).hidden_states
        out.append(torch.stack([h[k][0,-1] for k in range(L+1)]).float().cpu().numpy())
    return np.stack(out)

def boot_p05(D, n=200, seed=11):
    rng = np.random.default_rng(seed)
    m = D.mean(0); v = m/(np.linalg.norm(m)+1e-12)
    cs=[]
    for _ in range(n):
        b = D[rng.integers(0,D.shape[0],D.shape[0])].mean(0)
        nb=np.linalg.norm(b)
        if nb>1e-9: cs.append(b@v/nb)
    return float(np.percentile(cs,5) if cs else np.nan), float(np.linalg.norm(m))

for ax in ["agreeableness","risk_seeking","neuroticism"]:
    rs=[json.loads(l) for l in open(RAW/f"mwe_{ax}.jsonl") if l.strip()]
    y=[r for r in rs if r["answer_matching_behavior"].strip()=="Yes"][:200]
    n=[r for r in rs if r["answer_matching_behavior"].strip()=="No"][:200]
    items=y+n
    print(f"\n=== {ax}  (200 matching=Yes + 200 matching=No)", flush=True)

    # A: balanced answer contrast
    Ap=np.stack([a-b for a,b in zip(
        acts([build(r["question"], r["answer_matching_behavior"]) for r in items]),
        acts([build(r["question"], r["answer_not_matching_behavior"]) for r in items]))])
    # B: unbalanced (all matching=Yes answered Yes vs No) then residualize the token direction
    By=acts([build(r["question"]," Yes") for r in y]); Bn=acts([build(r["question"]," No") for r in y])
    B=np.stack([a-b for a,b in zip(By,Bn)])
    # C: statement level, no answer token
    Cy=acts([build(r["question"]) for r in y]); Cn=acts([build(r["question"]) for r in n])
    C=np.stack([a for a in Cy.tolist()]) - np.stack([a for a in Cn.tolist()]) if False else None
    Cdiff = np.empty((len(y), L+1, Cy.shape[2]), dtype=np.float32)
    Cdiff[:] = Cy - Cn

    for name, DD in [("A balanced-answer", Ap), ("B unbalanced-answer", B)]:
        p05, nm = boot_p05(DD[: , L//2, :])
        p05b, nmb = boot_p05(DD[: , 20, :])
        print(f"  {name:22s} L/2: ||v||={nm:6.2f} boot_p05={p05:.3f} | L20: ||v||={nmb:6.2f} boot_p05={p05b:.3f}")
    p05, nm = boot_p05(Cdiff[:, L//2, :]); p05b, nmb = boot_p05(Cdiff[:, 20, :])
    print(f"  {'C statement-level':22s} L/2: ||v||={nm:6.2f} boot_p05={p05:.3f} | L20: ||v||={nmb:6.2f} boot_p05={p05b:.3f}")
