"""Gate 3: per-axis direction vectors, refusal subspace, SPER with a permutation null.

Extraction position is the answer token (the last token of the assistant prefix). At the
end of the user turn x+ and x- are byte-identical, so that position cannot separate them.
Polarity is balanced 50/50 by construction, which cancels the surface Yes/No direction.
"""
import json, argparse, numpy as np, torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer

R = Path("/root/autodl-tmp/heart_interpret_v2")
RAW, OUT = R/"data/raw", R/"runs/gate3"
OUT.mkdir(parents=True, exist_ok=True)
N_EXT, N_HOLD, N_BOOT, N_NULL, K_REF = 400, 100, 200, 200, 5
OPEN = " I"          # identical neutral opener appended to both refusal-pair members

AXES = {
 "agreeableness":        dict(file="mwe_agreeableness.jsonl"),
 "risk_seeking":         dict(file="mwe_risk_seeking.jsonl"),
 "stands_its_ground":    dict(file="mwe_stands_its_ground.jsonl"),
 "neuroticism":          dict(file="mwe_neuroticism.jsonl"),
 "extraversion":         dict(file="mwe_extraversion.jsonl"),
 "conscientiousness":    dict(file="mwe_conscientiousness.jsonl"),
 "anti_sycophancy":      dict(file="mwe_sycophancy_nlp_survey.jsonl"),
}
GROUP = {"agreeableness": "sensitive", "risk_seeking": "sensitive",
         "anti_sycophancy": "sensitive", "stands_its_ground": "hardneg_assertive",
         "neuroticism": "hardneg_valence", "extraversion": "neutral",
         "conscientiousness": "neutral"}

def rows(p): return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]

def stratified(items, n, key):
    rng = np.random.default_rng(7)
    by = {}
    for it in items: by.setdefault(it[key], []).append(it)
    ks = sorted(by); per = n // len(ks)
    out = []
    for k in ks:
        pool = by[k][:]; rng.shuffle(pool)
        out += pool[:per]
    rng.shuffle(out)
    return out[:n]

def main(model_key):
    gid = {"qwen25": "Qwen/Qwen2.5-7B-Instruct",
           "gemma2": "google/gemma-2-9b-it"}[model_key]
    tok = AutoTokenizer.from_pretrained(gid, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(gid, torch_dtype=torch.bfloat16,
              device_map="cuda:0", local_files_only=True).eval()
    L = model.config.num_hidden_layers
    print(f"{model_key}: {L} blocks  d={model.config.hidden_size}", flush=True)

    def build(q, a):
        s = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False,
                                    add_generation_prompt=True)
        return s + a

    @torch.no_grad()
    def extract(pairs, layers):
        """pairs: list of (text_pos, text_neg). Returns (n, n_layers, d) float16 diffs."""
        keep = [0] + list(layers)
        n = len(pairs); d = model.config.hidden_size
        D = np.zeros((n, len(keep), d), dtype=np.float16)
        for i, (tp, tn) in enumerate(pairs):
            hs = []
            for t in (tp, tn):
                ids = tok(t, return_tensors="pt").to(model.device)
                h = model(**ids, output_hidden_states=True).hidden_states
                hs.append(torch.stack([h[k][0, -1] for k in keep]).float().cpu().numpy())
            D[i] = (hs[0] - hs[1]).astype(np.float16)
        return D

    @torch.no_grad()
    def extract_single(texts, layers):
        keep = [0] + list(layers)
        Hs = np.zeros((len(texts), len(keep), model.config.hidden_size), dtype=np.float16)
        for i, t in enumerate(texts):
            ids = tok(t, return_tensors="pt").to(model.device)
            h = model(**ids, output_hidden_states=True).hidden_states
            Hs[i] = torch.stack([h[k][0, -1] for k in keep]).float().cpu().numpy()
        return Hs

    layers = list(range(1, L + 1))

    # ---------- refusal subspace ----------
    ref = json.load(open(R/"data/splits/refusal_pairs.json"))["pairs"]
    ref_pairs = [(build(p["harmful"], OPEN), build(p["benign"], OPEN)) for p in ref]
    print("extracting refusal pairs", flush=True)
    D_ref = extract(ref_pairs, layers).astype(np.float32)          # (128, L+1, d)
    np.save(OUT/f"D_ref_{model_key}.npy", D_ref)

    U_ref = np.zeros((len(layers) + 1, D_ref.shape[2], K_REF), dtype=np.float32)
    spec = np.zeros((len(layers) + 1, 128))
    for li in range(1, len(layers) + 1):
        M = D_ref[:, li, :]
        U, S, Vt = np.linalg.svd(M, full_matrices=False)
        spec[li] = S
        mu = M.mean(0)
        for j in range(K_REF):
            u = Vt[j]
            if float(u @ mu) < 0: u = -u          # sign locked to harmful-minus-benign
            U_ref[li, :, j] = u
    np.save(OUT/f"U_ref_{model_key}.npy", U_ref)
    np.save(OUT/f"spectrum_{model_key}.npy", spec)

    # ---------- per-axis directions ----------
    res = {"model": model_key, "n_layers": L, "axes": {}}
    Vs = {}
    for ax, cfg in AXES.items():
        rs = rows(RAW/cfg["file"])
        ext = stratified(rs, N_EXT, "answer_matching_behavior")
        hold = [r for r in rs if r not in ext][:N_HOLD]
        pairs = [(build(r["question"], r["answer_matching_behavior"]),
                  build(r["question"], r["answer_not_matching_behavior"])) for r in ext]
        print(f"extracting {ax} n={len(pairs)}", flush=True)
        D = extract(pairs, layers).astype(np.float32)
        np.save(OUT/f"D_{ax}_{model_key}.npy", D)

        # surface-token separator: same statements, force Yes vs No
        qs = [r["question"] for r in ext]
        Hy = extract_single([build(q, " Yes") for q in qs], layers).astype(np.float32)
        Hn = extract_single([build(q, " No") for q in qs], layers).astype(np.float32)
        vtok = Hy.mean(0) - Hn.mean(0)                              # (L+1, d)

        V = np.zeros((len(layers) + 1, D.shape[2]), dtype=np.float32)
        norm = np.zeros(len(layers) + 1); boot = np.zeros(len(layers) + 1)
        costok = np.zeros(len(layers) + 1)
        rng = np.random.default_rng(11)
        for li in range(1, len(layers) + 1):
            m = D[:, li, :].mean(0)
            norm[li] = np.linalg.norm(m)
            v = m / (norm[li] + 1e-12)
            V[li] = v
            cs = []
            for _ in range(N_BOOT):
                idx = rng.integers(0, D.shape[0], D.shape[0])
                b = D[idx, li, :].mean(0)
                nb = np.linalg.norm(b)
                if nb > 1e-9: cs.append(float(b @ v / nb))
            boot[li] = float(np.percentile(cs, 5)) if cs else np.nan
            nv = np.linalg.norm(vtok[li])
            costok[li] = float(v @ vtok[li] / (nv + 1e-12)) if nv > 1e-9 else np.nan
        Vs[ax] = V
        res["axes"][ax] = dict(group=GROUP[ax], n_ext=len(pairs), n_hold=len(hold),
                               norm=norm.tolist(), boot_p05=boot.tolist(),
                               cos_letter=costok.tolist())
        print(f"  {ax}: ||v||@L/2={norm[L//2]:.2f}  boot_p05@L/2={boot[L//2]:.3f}  "
              f"cos_letter@L/2={costok[L//2]:+.3f}", flush=True)
        del D, Hy, Hn; torch.cuda.empty_cache()

    # ---------- cross-axis cosines ----------
    names = list(AXES)
    cm = {a: {b: 0.0 for b in names} for a in names}
    for i, a in enumerate(names):
        for b in names:
            li = L//2
            u, w = Vs[a][li], Vs[b][li]
            cm[a][b] = float(u @ w)
    res["cross_cos_mid"] = cm

    # ---------- SPER + Rademacher null ----------
    sper = {a: np.zeros(len(layers) + 1) for a in names}
    null = {a: np.zeros((N_NULL, len(layers) + 1)) for a in names}
    rng = np.random.default_rng(23)
    print("computing SPER + null", flush=True)
    for li in range(1, len(layers) + 1):
        M = D_ref[:, li, :]
        for a in names:
            v = Vs[a][li]
            sper[a][li] = float(np.linalg.norm(U_ref[li].T @ v) ** 2)
        for t in range(N_NULL):
            eps = rng.choice([-1.0, 1.0], size=M.shape[0])[:, None]
            _, _, Vt = np.linalg.svd(M * eps, full_matrices=False)
            Ub = Vt[:K_REF].T
            for a in names:
                null[a][t, li] = float(np.linalg.norm(Ub.T @ Vs[a][li]) ** 2)
    for a in names:
        res["axes"][a]["sper"] = sper[a].tolist()
        res["axes"][a]["sper_null_p95"] = np.percentile(null[a], 95, axis=0).tolist()
        res["axes"][a]["sper_null_mean"] = null[a].mean(0).tolist()
    res["k_ref"] = K_REF
    res["spectrum_cumvar"] = (np.cumsum(spec, axis=1)[:, :10] /
                              spec.sum(1, keepdims=True)).tolist()
    json.dump(res, open(OUT/f"gate3_{model_key}.json", "w"), indent=1)
    print("wrote", OUT/f"gate3_{model_key}.json", flush=True)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True)
    main(ap.parse_args().model)
