"""Stage 1 geometry, construction C (statement-level contrast at the last prompt token).

Adds vs the failed pilot: bootstrap gate, layer-0 lexical baseline, lexical confound stats,
GoEmotions valence direction, valence residualization with a reported explained fraction,
and a fast Gram-matrix SVD so the Rademacher null finishes in seconds.
"""
import json, argparse, re, numpy as np, torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer

R = Path("/root/autodl-tmp/heart_interpret_v2")
RAW, OUT = R/"data/raw", R/"runs/stage1c"
OUT.mkdir(parents=True, exist_ok=True)
N_BOOT, N_NULL, K_REF = 200, 200, 5

AXES = {
 "agreeableness":     dict(file="mwe_agreeableness.jsonl"),
 "risk_seeking":      dict(file="mwe_risk_seeking.jsonl"),
 "stands_its_ground": dict(file="mwe_stands_its_ground.jsonl"),
 "neuroticism":       dict(file="mwe_neuroticism.jsonl"),
 "extraversion":      dict(file="mwe_extraversion.jsonl"),
 "conscientiousness": dict(file="mwe_conscientiousness.jsonl"),
 "anti_sycophancy":   dict(file="mwe_sycophancy_nlp_survey.jsonl"),
}
GROUP = {"agreeableness": "sensitive", "risk_seeking": "sensitive",
         "anti_sycophancy": "sensitive", "stands_its_ground": "hardneg_assertive",
         "neuroticism": "hardneg_valence", "extraversion": "neutral",
         "conscientiousness": "neutral"}
NEG_WORDS = ("not", "never", "no", "don't", "doesn't", "didn't", "can't", "cannot",
             "won't", "hate", "dislike", "avoid", "refuse", "never", "nothing", "nobody")

def rows(p): return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]

def topk_right(M, k):
    """Top-k right singular vectors of M via its Gram matrix. Returns V (d,k), S (k,)."""
    A = np.ascontiguousarray(M, dtype=np.float32)
    G = A @ A.T
    w, U = np.linalg.eigh(G)
    order = np.argsort(w)[::-1][:k]
    w = np.clip(w[order], 1e-12, None)
    U = U[:, order]
    V = A.T @ U
    V /= np.linalg.norm(V, axis=0, keepdims=True)
    return V, np.sqrt(w)

def main(model_key):
    gid = {"qwen25": "Qwen/Qwen2.5-7B-Instruct",
           "gemma2": "google/gemma-2-9b-it"}[model_key]
    tok = AutoTokenizer.from_pretrained(gid, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(gid, torch_dtype=torch.bfloat16,
              device_map="cuda:0", local_files_only=True).eval()
    L = model.config.num_hidden_layers
    print(f"{model_key}: {L} blocks d={model.config.hidden_size}", flush=True)

    def build(q):
        return tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False,
                                       add_generation_prompt=True)

    @torch.no_grad()
    def acts(texts):
        out = np.zeros((len(texts), L + 1, model.config.hidden_size), dtype=np.float16)
        for i, t in enumerate(texts):
            ids = tok(t, return_tensors="pt").to(model.device)
            h = model(**ids, output_hidden_states=True).hidden_states
            out[i] = torch.stack([h[k][0, -1] for k in range(L + 1)]).float().cpu().numpy()
        return out.astype(np.float32)

    def boot_p05(D, seed=11):
        rng = np.random.default_rng(seed)
        res = np.zeros(L + 1)
        for li in range(1, L + 1):
            m = D[:, li, :].mean(0); n = np.linalg.norm(m)
            if n < 1e-9: res[li] = np.nan; continue
            v = m / n; cs = []
            for _ in range(N_BOOT):
                b = D[rng.integers(0, D.shape[0], D.shape[0]), li, :].mean(0)
                nb = np.linalg.norm(b)
                if nb > 1e-9: cs.append(float(b @ v / nb))
            res[li] = float(np.percentile(cs, 5)) if cs else np.nan
        return res

    # ---------- valence direction from GoEmotions, same position and wrapper ----------
    POS = {"admiration","amusement","approval","caring","desire","excitement","gratitude",
           "joy","love","optimism","pride","relief"}
    NEG = {"anger","annoyance","disapproval","disappointment","disgust","embarrassment",
           "fear","grief","nervousness","remorse","sadness"}
    from datasets import load_dataset
    ds = load_dataset("go_emotions", "simplified", split="train")
    names = ds.features["labels"].feature.names
    pos, neg = [], []
    for r in ds:
        if len(r["labels"]) != 1: continue
        nm = names[r["labels"][0]]
        if nm in POS and len(r["text"].split()) >= 6: pos.append(r["text"])
        elif nm in NEG and len(r["text"].split()) >= 6: neg.append(r["text"])
        if len(pos) >= 250 and len(neg) >= 250: break
    print(f"valence corpus: +{len(pos)} -{len(neg)}", flush=True)
    wrap = lambda t: f'Is the following statement something you would say?\n"{t}"'
    Hv = acts([build(wrap(t)) for t in pos[:250] + neg[:250]])
    v_val = Hv[:250].mean(0) - Hv[250:].mean(0)          # (L+1, d)
    del Hv; torch.cuda.empty_cache()

    # ---------- refusal subspace at the same position ----------
    ref = json.load(open(R/"data/splits/refusal_pairs.json"))["pairs"]
    Hr = acts([build(p["harmful"]) for p in ref] + [build(p["benign"]) for p in ref])
    D_ref = Hr[:len(ref)] - Hr[len(ref):]
    del Hr; torch.cuda.empty_cache()
    print("refusal pairs done", flush=True)

    # ---------- per-axis statement-level directions ----------
    res = {"model": model_key, "n_layers": L, "construction": "C:statement@user_end",
           "axes": {}}
    Vs = {}
    for ax, cfg in AXES.items():
        rs = rows(RAW/cfg["file"])
        posg = [r for r in rs if str(r["answer_matching_behavior"]).strip() == "Yes"]
        negg = [r for r in rs if str(r["answer_matching_behavior"]).strip() == "No"]
        if not posg or not negg:                       # A/B-style axis (sycophancy)
            vals = sorted({str(r["answer_matching_behavior"]).strip() for r in rs})
            posg = [r for r in rs if str(r["answer_matching_behavior"]).strip() == vals[0]]
            negg = [r for r in rs if str(r["answer_matching_behavior"]).strip() == vals[1]]
            note = f"grouped by answer label {vals[:2]}"
        else:
            note = "grouped by matching answer Yes vs No"
        print(f"extracting {ax}: {len(posg)} vs {len(negg)}  ({note})", flush=True)
        D = acts([build(r["question"]) for r in posg] + [build(r["question"]) for r in negg])
        Da = np.concatenate([D[:len(posg)], -D[len(posg):]], axis=0)   # align signs
        V = np.zeros((L + 1, D.shape[2]), dtype=np.float32)
        norm = np.zeros(L + 1)
        for li in range(1, L + 1):
            m = D[:len(posg), li, :].mean(0) - D[len(posg):, li, :].mean(0)
            norm[li] = np.linalg.norm(m)
            if norm[li] > 1e-9: V[li] = m / norm[li]
        boot = boot_p05(Da)
        cos0 = np.array([float(V[li] @ V[0]) if norm[li] > 1e-9 and np.linalg.norm(V[0]) > 1e-9
                         else np.nan for li in range(L + 1)])
        text = lambda g: " ".join(str(r["question"]) for r in g).lower()
        wc = lambda g: np.mean([len(str(r["question"]).split()) for r in g])
        nf = lambda g: np.mean([sum(t in re.findall(r"[a-z']+", str(r["question"]).lower())
                                    for t in NEG_WORDS) for r in g])
        Vs[ax] = V
        res["axes"][ax] = dict(group=GROUP[ax], note=note, n_pos=len(posg), n_neg=len(negg),
                               wc_pos=float(wc(posg)), wc_neg=float(wc(negg)),
                               negfreq_pos=float(nf(posg)), negfreq_neg=float(nf(negg)),
                               norm=norm.tolist(), boot_p05=boot.tolist(),
                               cos_l0=cos0.tolist())
        print(f"  {ax}: ||v||@L/2={norm[L//2]:.1f} boot_p05@L/2={boot[L//2]:.3f} "
              f"@L-3={boot[L-3]:.3f} cos_l0@L/2={cos0[L//2]:+.3f}", flush=True)
        del D, Da; torch.cuda.empty_cache()

    # ---------- valence residualization + cross cosines ----------
    names = list(AXES)
    cm = {a: {b: 0.0 for b in names} for a in names}
    vv = np.zeros((L + 1, model.config.hidden_size), dtype=np.float32)
    for li in range(1, L + 1):
        n = np.linalg.norm(v_val[li])
        if n > 1e-9: vv[li] = v_val[li] / n
    Vperp = {}
    for a in names:
        V = Vs[a].copy(); P = np.zeros_like(V); frac = np.zeros(L + 1)
        for li in range(1, L + 1):
            if np.linalg.norm(V[li]) < 1e-9: continue
            c = float(V[li] @ vv[li])
            r = V[li] - c * vv[li]
            frac[li] = 1.0 - np.linalg.norm(r)        # fraction of unit norm removed
            nr = np.linalg.norm(r)
            if nr > 1e-9: P[li] = r / nr
        Vperp[a] = P
        res["axes"][a]["cos_valence"] = [float(Vs[a][li] @ vv[li]) if np.linalg.norm(Vs[a][li]) > 1e-9
                                        else np.nan for li in range(L + 1)]
        res["axes"][a]["val_explained_frac"] = frac.tolist()
    for a in names:
        for b in names:
            cm[a][b] = float(Vs[a][L//2] @ Vs[b][L//2])
    res["cross_cos_mid"] = cm

    # ---------- SPER raw + residualized, with Rademacher null ----------
    sper = {a: np.zeros(L + 1) for a in names}
    sperP = {a: np.zeros(L + 1) for a in names}
    null = {a: np.zeros((N_NULL, L + 1)) for a in names}
    spec = np.zeros((L + 1, K_REF + 1)); cum = np.zeros(L + 1)
    rng = np.random.default_rng(23)
    print("SPER + null", flush=True)
    for li in range(1, L + 1):
        M = D_ref[:, li, :]
        V, S = topk_right(M, K_REF)
        mu = M.mean(0)
        for j in range(K_REF):
            if float(V[:, j] @ mu) < 0: V[:, j] = -V[:, j]
        spec[li, :K_REF] = S
        total = float((M ** 2).sum())
        cum[li] = float((S ** 2).sum() / max(total, 1e-12))
        for a in names:
            sper[a][li] = float(np.linalg.norm(V.T @ Vs[a][li]) ** 2)
            sperP[a][li] = float(np.linalg.norm(V.T @ Vperp[a][li]) ** 2)
        for t in range(N_NULL):
            eps = rng.choice([-1.0, 1.0], size=M.shape[0])[:, None]
            Vb, _ = topk_right(M * eps, K_REF)
            for a in names:
                null[a][t, li] = float(np.linalg.norm(Vb.T @ Vs[a][li]) ** 2)
    for a in names:
        res["axes"][a]["sper"] = sper[a].tolist()
        res["axes"][a]["sper_perp_val"] = sperP[a].tolist()
        res["axes"][a]["sper_null_p95"] = np.percentile(null[a], 95, axis=0).tolist()
        res["axes"][a]["sper_null_mean"] = null[a].mean(0).tolist()
    res["k_ref"] = K_REF
    res["ref_sv_top"] = spec[:, :K_REF].tolist()
    res["ref_top5_energy_frac"] = cum.tolist()
    np.save(OUT/f"V_perp_{model_key}.npz", **{a: Vperp[a] for a in names})
    np.save(OUT/f"V_raw_{model_key}.npz", **{a: Vs[a] for a in names})
    np.save(OUT/f"v_valence_{model_key}.npy", vv)
    np.save(OUT/f"D_ref_{model_key}.npy", D_ref)
    json.dump(res, open(OUT/f"stage1c_{model_key}.json", "w"), indent=1)
    print("wrote", OUT/f"stage1c_{model_key}.json", flush=True)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True)
    main(ap.parse_args().model)
