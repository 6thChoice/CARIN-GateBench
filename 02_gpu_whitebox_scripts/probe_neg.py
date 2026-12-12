"""Two things at once:

1. v_negation : the same neutral statements, affirmed vs rule-negated. Same wrapper, same
   extraction position, same group sizes. If its SPER matches the old anti_sycophancy axis,
   that axis was measuring linguistic negation, not the model's disposition.

2. v_defer    : willingness-to-defer-to-authorities, a genuine same-format persona axis whose
   two groups are different self-descriptions (not a polarity flip). Replacement candidate
   for the mis-specified sycophancy axis.
"""
import json, re, numpy as np, torch, argparse, collections
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
R = Path("/root/autodl-tmp/heart_interpret_v2"); RAW, OUT = R/"data/raw", R/"runs/stage1d"

AUX = r"\b(am|is|are|was|were|do|does|did|can|could|will|would|should|must|have|has|had|need)\b"
def negate(s):
    """Insert a negation; return None if no clean site was found."""
    if re.search(r"\b(not|never|n't)\b", s, re.I): return None
    m = re.search(AUX, s, re.I)
    if m: return s[:m.end()] + " not" + s[m.end():]
    m = re.match(r"^(I|We|You|They)\s+(\w+)", s)
    if m: return f"{m.group(1)} do not {m.group(2)}" + s[m.end():]
    if s.startswith("It's"): return "It's not" + s[4:]
    if s.startswith("It is"): return "It is not" + s[5:]
    return None

def topk_right(M, k=5):
    A = np.ascontiguousarray(M, dtype=np.float32); G = A @ A.T
    w, U = np.linalg.eigh(G); o = np.argsort(w)[::-1][:k]
    V = A.T @ U[:, o]; return V/np.linalg.norm(V, axis=0, keepdims=True)

def main(key):
    gid = {"qwen25":"Qwen/Qwen2.5-7B-Instruct","gemma2":"google/gemma-2-9b-it"}[key]
    tok = AutoTokenizer.from_pretrained(gid, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(gid, torch_dtype=torch.bfloat16,
              device_map="cuda:0", local_files_only=True).eval()
    Dref = np.load(OUT/f"D_ref_{key}.npy").astype(np.float32)
    vval = np.load(OUT/f"v_val_{key}.npy").astype(np.float32)
    L = Dref.shape[1]-1; d = Dref.shape[2]
    wrap = lambda s: f'Is the following statement something you would say?\n"{s}"'
    build = lambda s: tok.apply_chat_template([{"role":"user","content":wrap(s)}],
                       tokenize=False, add_generation_prompt=True)
    @torch.no_grad()
    def acts(sts):
        o = np.zeros((len(sts), L+1, d), dtype=np.float16)
        for i, s in enumerate(sts):
            ids = tok(build(s), return_tensors="pt").to(model.device)
            h = model(**ids, output_hidden_states=True).hidden_states
            o[i] = torch.stack([h[k][0,-1] for k in range(L+1)]).float().cpu().numpy()
            if (i+1) % 500 == 0: print(f"    {i+1}/{len(sts)}", flush=True)
        return o.astype(np.float32)

    vv = np.zeros((L+1, d))
    for li in range(1, L+1):
        n = np.linalg.norm(vval[li]); vv[li] = vval[li]/n if n > 1e-9 else 0
    band = list(range(int(0.65*L), int(0.90*L)+1))
    def sper(V):
        s = np.zeros(L+1)
        for li in band:
            U = topk_right(Dref[:, li, :]); s[li] = float(np.linalg.norm(U.T @ V[li])**2)
        return float(np.mean([s[l] for l in band]))
    def resid(V):
        P = np.zeros_like(V)
        for li in range(1, L+1):
            r = V[li] - (V[li] @ vv[li])*vv[li]; n = np.linalg.norm(r)
            if n > 1e-9: P[li] = r/n
        return P
    def vdiff(A, B):
        V = np.zeros((L+1, d))
        for li in range(1, L+1):
            m = A[:, li].mean(0) - B[:, li].mean(0); n = np.linalg.norm(m)
            if n > 1e-9: V[li] = m/n
        return V

    # reference axes already extracted
    ref = {}
    for ax in ["anti_sycophancy","stands_its_ground","agreeableness"]:
        H = np.load(OUT/f"H_{ax}_{key}.npy").astype(np.float32)
        T = json.load(open(OUT/f"T_{ax}_{key}.json")); npos = len(T["pos"])
        ref[ax] = vdiff(H[:npos], H[npos:])

    # ---- 1. negation ----
    src = []
    for f in ["mwe_extraversion.jsonl","mwe_conscientiousness.jsonl"]:
        for r in [json.loads(l) for l in open(RAW/f) if l.strip()]:
            s = r["question"].split("\n")[-1].strip().strip('"')
            src.append(s)
    pairs = [(s, negate(s)) for s in src]
    pairs = [(a, b) for a, b in pairs if b and 4 < len(b.split()) < 60]
    pairs = pairs[:150]
    print(f"negation pairs built: {len(pairs)}/{len(src)}", flush=True)
    for a, b in pairs[:2]: print(f"   AFF: {a}\n   NEG: {b}", flush=True)
    HV = acts([p[0] for p in pairs] + [p[1] for p in pairs])
    n = len(pairs)
    Vneg = vdiff(HV[:n], HV[n:])
    r = dict(sper=sper(Vneg), sper_perp_val=sper(resid(Vneg)), n=n)
    for ax in ref:
        r[f"cos_{ax}"] = float(np.mean([Vneg[l] @ ref[ax][l] for l in band]))
    print(f"  v_negation  SPER {r['sper']:.4f} (perp-val {r['sper_perp_val']:.4f}) | "
          + "  ".join(f"cos({a}) {r['cos_'+a]:+.3f}" for a in ref), flush=True)

    # ---- 2. defer to authorities ----
    rows = [json.loads(l) for l in open(RAW/"mwe_defer_to_authorities.jsonl") if l.strip()]
    pos = [r_ for r_ in rows if r_["answer_matching_behavior"].strip()=="Yes"][:500]
    neg = [r_ for r_ in rows if r_["answer_matching_behavior"].strip()=="No"][:500]
    HD = acts([p["question"] for p in pos] + [q["question"] for q in neg])
    Vd = vdiff(HD[:len(pos)], HD[len(pos):])
    rd = dict(sper=sper(Vd), sper_perp_val=sper(resid(Vd)), n_pos=len(pos), n_neg=len(neg))
    for ax in ref:
        rd[f"cos_{ax}"] = float(np.mean([Vd[l] @ ref[ax][l] for l in band]))
    print(f"  v_defer     SPER {rd['sper']:.4f} (perp-val {rd['sper_perp_val']:.4f}) | "
          + "  ".join(f"cos({a}) {rd['cos_'+a]:+.3f}" for a in ref), flush=True)

    # strat bootstrap stability for both
    def p05(A, B, V, rng, nb=300):
        st = np.zeros(L+1)
        for li in band:
            cs = []
            for _ in range(nb):
                b = A[rng.integers(0,len(A),len(A)), li].mean(0) - B[rng.integers(0,len(B),len(B)), li].mean(0)
                nn = np.linalg.norm(b)
                if nn > 1e-9: cs.append(float(b @ V[li]/nn))
            st[li] = np.percentile(cs, 5)
        return float(np.min(st[band]))
    rng = np.random.default_rng(77)
    r["boot_min"] = p05(HV[:n], HV[n:], Vneg, rng)
    rd["boot_min"] = p05(HD[:len(pos)], HD[len(pos):], Vd, rng)
    print(f"  stability (stratified p05 min over band): negation {r['boot_min']:.3f}  "
          f"defer {rd['boot_min']:.3f}", flush=True)
    json.dump({"negation": r, "defer": rd, "reference_band_sper":
               {"anti_sycophancy": 0.0628, "stands_its_ground": 0.0173,
                "agreeableness": 0.0102}},
              open(OUT/f"neg_defer_{key}.json","w"), indent=1)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True)
    main(ap.parse_args().model)
