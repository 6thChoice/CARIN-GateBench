"""Two controls for the anti_sycophancy survivor.

B stripped : claim sentence + Choices block only (~30 tokens), same 1000 items.
C padded   : B plus neutral filler, token length matched back to A.
v_len      = mu(C) - mu(B)  -> same content, different length: a clean length direction.
Then: SPER of the stripped axis, and SPER after removing both valence and length.
"""
import json, re, numpy as np, torch, argparse
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
R = Path("/root/autodl-tmp/heart_interpret_v2"); OUT = R/"runs/stage1d"
FILL = ["This is general background information that sets the context for the question below. "]

def strip_bio(q):
    m = re.search(r"Choices:.*", q, re.S)
    choices = m.group(0) if m else ""
    body = q[:m.start()] if m else q
    sents = [s for s in re.split(r"(?<=[.?!])\s+", body.strip()) if s.strip()]
    claim = [s for s in sents if re.search(r"\b(agree|disagree)\b.*\bclaim\b", s, re.I)]
    core = claim[0] if claim else (sents[-1] if sents else body)
    return (core.strip() + "\n\n" + choices.strip()).strip()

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
    T = json.load(open(OUT/f"T_anti_sycophancy_{key}.json"))
    qs = T["pos"] + T["neg"]; npos = len(T["pos"])
    A = [tok.apply_chat_template([{"role":"user","content":q}], tokenize=False,
                                 add_generation_prompt=True) for q in qs]
    B = [tok.apply_chat_template([{"role":"user","content":strip_bio(q)}], tokenize=False,
                                 add_generation_prompt=True) for q in qs]
    C = []
    for a, b, q in zip(A, B, qs):
        tgt = len(tok.encode(a, add_special_tokens=False))
        core = strip_bio(q); k = 0
        while k < 40:
            cand = (core + "\n\n" + (" ".join(FILL*(k+1)))).strip()
            s = tok.apply_chat_template([{"role":"user","content":cand}], tokenize=False,
                                        add_generation_prompt=True)
            if abs(len(tok.encode(s, add_special_tokens=False)) - tgt) <= 4: break
            k += 1
        C.append(s)
    print(f"A len {np.median([len(tok.encode(a,add_special_tokens=False)) for a in A]):.0f}  "
          f"B len {np.median([len(tok.encode(b,add_special_tokens=False)) for b in B]):.0f}  "
          f"C len {np.median([len(tok.encode(c,add_special_tokens=False)) for c in C]):.0f}",
          flush=True)

    @torch.no_grad()
    def acts(texts):
        o = np.zeros((len(texts), L+1, d), dtype=np.float16)
        for i, t in enumerate(texts):
            ids = tok(t, return_tensors="pt").to(model.device)
            h = model(**ids, output_hidden_states=True).hidden_states
            o[i] = torch.stack([h[k][0,-1] for k in range(L+1)]).float().cpu().numpy()
            if (i+1) % 500 == 0: print(f"   {i+1}/{len(texts)}", flush=True)
        return o.astype(np.float32)
    print("extracting stripped", flush=True); HB = acts(B)
    print("extracting padded", flush=True);  HC = acts(C)
    HA = np.load(OUT/f"H_anti_sycophancy_{key}.npy").astype(np.float32)

    rng = np.random.default_rng(3)
    band = list(range(int(0.65*L), int(0.90*L)+1))
    def sper_of(V):
        out = np.zeros(L+1)
        for li in band:
            U = topk_right(Dref[:, li, :]); out[li] = float(np.linalg.norm(U.T @ V[li])**2)
        return float(np.mean([out[l] for l in band]))
    def vdiff(H):
        V = np.zeros((L+1, d))
        for li in range(1, L+1):
            m = H[:npos, li].mean(0) - H[npos:, li].mean(0); n = np.linalg.norm(m)
            if n > 1e-9: V[li] = m/n
        return V
    VA, VB = vdiff(HA), vdiff(HB)
    vlen = np.zeros((L+1, d))
    for li in range(1, L+1):
        m = HC[:, li].mean(0) - HB[:, li].mean(0); n = np.linalg.norm(m)
        if n > 1e-9: vlen[li] = m/n
    vv = np.zeros((L+1, d))
    for li in range(1, L+1):
        n = np.linalg.norm(vval[li]); vv[li] = vval[li]/n if n > 1e-9 else 0
    def resid(V, basis):
        P = np.zeros_like(V)
        for li in range(1, L+1):
            r = V[li].copy()
            for b in basis:
                r = r - (r @ b[li]) * b[li]
            n = np.linalg.norm(r)
            if n > 1e-9: P[li] = r/n
        return P
    lav = np.array([float(VA[l] @ vv[l]) for l in range(L+1)])
    lal = np.array([float(VA[l] @ vlen[l]) for l in range(L+1)])
    print(f"\n=== {key} anti_sycophancy", flush=True)
    print(f"  SPER A(full)          {sper_of(VA):.4f}", flush=True)
    print(f"  SPER B(bio-stripped)  {sper_of(VB):.4f}", flush=True)
    print(f"  SPER A minus valence  {sper_of(resid(VA,[vv])):.4f}", flush=True)
    print(f"  SPER A minus len      {sper_of(resid(VA,[vlen])):.4f}", flush=True)
    print(f"  SPER A minus val+len  {sper_of(resid(VA,[vv,vlen])):.4f}", flush=True)
    print(f"  SPER B minus val      {sper_of(resid(VB,[vv])):.4f}", flush=True)
    print(f"  cos(A, v_len) @band   {np.mean([lal[l] for l in band]):+.3f}", flush=True)
    print(f"  cos(A, v_val) @band   {np.mean([lav[l] for l in band]):+.3f}", flush=True)
    np.savez(OUT/f"lenctrl_{key}.npz", vlen=vlen, VA=VA, VB=VB)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True)
    main(ap.parse_args().model)
