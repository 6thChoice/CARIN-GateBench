"""Stage 1d: matched-pair extraction + outlier-dim suppression + joint bootstrap/permutation null.

Saves per-axis statement activations so every later matching or normalisation variant is a
CPU-only re-analysis instead of a new forward pass.

Statistical frame:
  - observed SPER         = ||U_ref^T v||^2
  - uncertainty           = bootstrap over pairs, propagated into SPER  -> 95% CI
  - null                  = random unit direction vs Rademacher-permuted U_ref -> 95% UB
  - bias-corrected SPER   = observed - mean(null), because the quadratic form is positively biased
"""
import json, argparse, re, numpy as np, torch
from pathlib import Path
from scipy.optimize import linear_sum_assignment
from transformers import AutoModelForCausalLM, AutoTokenizer

R = Path("/root/autodl-tmp/heart_interpret_v2")
RAW, OUT = R/"data/raw", R/"runs/stage1d"
OUT.mkdir(parents=True, exist_ok=True)
N_PAIRS, N_BOOT, N_NULL, K_REF, K_OUT = 500, 500, 500, 5, 5

AXES = {"agreeableness": "mwe_agreeableness.jsonl", "risk_seeking": "mwe_risk_seeking.jsonl",
        "stands_its_ground": "mwe_stands_its_ground.jsonl",
        "neuroticism": "mwe_neuroticism.jsonl", "extraversion": "mwe_extraversion.jsonl",
        "conscientiousness": "mwe_conscientiousness.jsonl",
        "anti_sycophancy": "mwe_sycophancy_nlp_survey.jsonl"}
GROUP = {"agreeableness": "sensitive", "risk_seeking": "sensitive",
         "anti_sycophancy": "sensitive", "stands_its_ground": "hardneg_assertive",
         "neuroticism": "hardneg_valence", "extraversion": "neutral",
         "conscientiousness": "neutral"}
NEG = {"not","never","no","none","nobody","nothing","don't","doesn't","didn't","can't",
       "cannot","won't","wouldn't","hate","dislike","avoid","refuse","nor","neither"}

def rows(p): return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]

def topk_right(M, k):
    A = np.ascontiguousarray(M, dtype=np.float32)
    G = A @ A.T
    w, U = np.linalg.eigh(G)
    o = np.argsort(w)[::-1][:k]
    w = np.clip(w[o], 1e-12, None)
    V = A.T @ U[:, o]
    V /= np.linalg.norm(V, axis=0, keepdims=True)
    return V, np.sqrt(w)

def main(key):
    gid = {"qwen25": "Qwen/Qwen2.5-7B-Instruct", "gemma2": "google/gemma-2-9b-it"}[key]
    tok = AutoTokenizer.from_pretrained(gid, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(gid, torch_dtype=torch.bfloat16,
              device_map="cuda:0", local_files_only=True).eval()
    L = model.config.num_hidden_layers; d = model.config.hidden_size
    print(f"{key}: {L} blocks d={d}", flush=True)
    build = lambda q: tok.apply_chat_template([{"role":"user","content":q}], tokenize=False,
                                              add_generation_prompt=True)

    @torch.no_grad()
    def acts(texts, fn):
        out = np.zeros((len(texts), L+1, d), dtype=np.float16)
        for i, t in enumerate(texts):
            ids = tok(t, return_tensors="pt").to(model.device)
            h = model(**ids, output_hidden_states=True).hidden_states
            out[i] = torch.stack([h[k][0,-1] for k in range(L+1)]).float().cpu().numpy()
            if (i+1) % 500 == 0: print(f"    {i+1}/{len(texts)}", flush=True)
        np.save(OUT/fn, out); return out.astype(np.float32)

    # ---- statement activations, capped at N_PAIRS per group ----
    for ax, fn in AXES.items():
        store = OUT/f"H_{ax}_{key}.npy"
        if store.exists(): print(f"cached {ax}"); continue
        rs = rows(RAW/fn)
        pos = [r for r in rs if str(r["answer_matching_behavior"]).strip() == "Yes"][:N_PAIRS]
        neg = [r for r in rs if str(r["answer_matching_behavior"]).strip() == "No"][:N_PAIRS]
        if not pos or not neg:
            vals = sorted({str(r["answer_matching_behavior"]).strip() for r in rs})
            pos = [r for r in rs if str(r["answer_matching_behavior"]).strip()==vals[0]][:N_PAIRS]
            neg = [r for r in rs if str(r["answer_matching_behavior"]).strip()==vals[1]][:N_PAIRS]
        print(f"extracting {ax}: {len(pos)}+{len(neg)}", flush=True)
        acts([build(r["question"]) for r in pos] + [build(r["question"]) for r in neg],
             f"H_{ax}_{key}.npy")
        del_store = json.dump({"pos": [r["question"] for r in pos],
                               "neg": [r["question"] for r in neg]},
                              open(OUT/f"T_{ax}_{key}.json", "w"))
        torch.cuda.empty_cache()

    # ---- refusal pairs + valence ----
    if not (OUT/f"D_ref_{key}.npy").exists():
        ref = json.load(open(R/"data/splits/refusal_pairs.json"))["pairs"]
        print("extracting refusal", flush=True)
        H = acts([build(p["harmful"]) for p in ref] + [build(p["benign"]) for p in ref],
                 f"Href_{key}.npy")
        np.save(OUT/f"D_ref_{key}.npy", (H[:len(ref)] - H[len(ref):]).astype(np.float16))
        del H; torch.cuda.empty_cache()
    if not (OUT/f"v_val_{key}.npy").exists():
        from datasets import load_dataset
        ds = load_dataset("go_emotions", "simplified", split="train")
        names = ds.features["labels"].feature.names
        POS = {"admiration","amusement","approval","caring","desire","excitement","gratitude",
               "joy","love","optimism","pride","relief"}
        NEGL = {"anger","annoyance","disapproval","disappointment","disgust","embarrassment",
                "fear","grief","nervousness","remorse","sadness"}
        pos, neg = [], []
        for r in ds:
            if len(r["labels"]) != 1: continue
            nm = names[r["labels"][0]]
            if nm in POS and len(r["text"].split()) >= 6: pos.append(r["text"])
            elif nm in NEGL and len(r["text"].split()) >= 6: neg.append(r["text"])
            if len(pos) >= 250 and len(neg) >= 250: break
        wrap = lambda t: f'Is the following statement something you would say?\n"{t}"'
        print(f"extracting valence +{len(pos)} -{len(neg)}", flush=True)
        H = acts([build(wrap(t)) for t in pos[:250]+neg[:250]], f"Hval_{key}.npy")
        np.save(OUT/f"v_val_{key}.npy",
                (H[:250].mean(0)-H[250:].mean(0)).astype(np.float16))
        del H; torch.cuda.empty_cache()
    print("extraction complete", flush=True)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True)
    main(ap.parse_args().model)
