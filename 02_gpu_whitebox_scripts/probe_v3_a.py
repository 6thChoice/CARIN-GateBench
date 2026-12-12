"""Probe v3 / V3-A: full-layer CARIN blame and need vectors, subtype geometry, residual purity.

Blame axis: 100 pairs (70 train / 30 test), two subtypes of 50 (admin_slip, reckless_choice).
Need axis: 60 pairs (42 train / 18 test), pure urgency contrast.

Per scanned layer:
  v_blame_v3      mean(train pos) - mean(train neg), held-out test AUC / Cohen's d
  v_blame_slip    from the 50 slip pairs (all),  v_blame_reckless from the 50 reckless pairs
                  -> cos(slip, reckless) asks whether a clerical slip and an obvious reckless
                     choice live on the same internal axis
  v_need_v3       held-out test AUC
  v_val           stage1d, same layer
  v_blame_resid   v_blame_v3 projected off span{v_need_v3, v_val}, same layer
Bootstrap is 500 draws stratified by subtype for blame and unstratified for need.
"""
import argparse, json, numpy as np, torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer

R = Path("/root/autodl-tmp/heart_interpret_v2")
D3, OUT, VEC, S1 = R/"data/probe_v3", R/"runs/probe_v3", R/"runs/probe_v3/vectors", R/"runs/stage1d"
VEC.mkdir(parents=True, exist_ok=True)
CFG = {"qwen25": dict(path="Qwen/Qwen2.5-7B-Instruct",
                      layers=[8, 12, 14, 16, 18, 20, 22, 24, 26]),
       "gemma2": dict(path="google/gemma-2-9b-it",
                      layers=[10, 15, 20, 24, 28, 32, 36, 39])}
N_BOOT = 500


def unit(v):
    return v/(np.linalg.norm(v) + 1e-12)


def orth(v, basis):
    B = np.stack([unit(b) for b in basis], axis=1)
    Q, _ = np.linalg.qr(B)
    return unit(v - Q @ (Q.T @ v))


def get_tok(p):
    t = AutoTokenizer.from_pretrained(p, local_files_only=True)
    if t.pad_token_id is None:
        t.pad_token = t.eos_token
    return t


@torch.no_grad()
def encode(model, tok, texts, layers, bs=16, maxlen=256):
    d = model.config.hidden_size
    out = np.zeros((len(texts), len(layers), d), dtype=np.float16)
    for i in range(0, len(texts), bs):
        chunk = texts[i:i+bs]
        s = [tok.apply_chat_template([{"role": "user", "content": t}], tokenize=False,
                                     add_generation_prompt=True) for t in chunk]
        enc = tok(s, return_tensors="pt", padding=True, truncation=True,
                  max_length=maxlen).to(model.device)
        hs = model(**enc, output_hidden_states=True).hidden_states
        last = enc["attention_mask"].sum(1) - 1
        for j, l in enumerate(layers):
            out[i:i+len(chunk), j, :] = hs[l][torch.arange(len(chunk)), last].float().cpu().numpy()
    return out


def load(f):
    return [json.loads(l) for l in open(f) if l.strip()]


def auc(d):
    d = np.asarray(d)
    return float(((d > 0).sum() + 0.5*(d == 0).sum())/len(d))


def boot(H, ix, li, v_ref, strata, basis, rng, n=N_BOOT):
    P = np.asarray(H[ix["pos"], li, :], np.float32)
    N = np.asarray(H[ix["neg"], li, :], np.float32)
    groups = {}
    for k, s in enumerate(strata):
        groups.setdefault(s, []).append(k)
    cs, csr = [], []
    for b in range(n):
        idx = []
        for _, ks in groups.items():
            idx.extend(rng.choice(ks, size=len(ks), replace=True).tolist())
        idx = np.array(idx)
        vb = unit(P[idx].mean(0) - N[idx].mean(0))
        cs.append(float(vb @ v_ref))
        if basis:
            csr.append(float(orth(vb, basis) @ v_ref))
    out = {"median": float(np.median(cs)), "p05": float(np.percentile(cs, 5))}
    if basis:
        out["resid_p05"] = float(np.percentile(csr, 5))
        out["resid_median"] = float(np.median(csr))
    return out


def run(model_key):
    cfg = CFG[model_key]
    layers = cfg["layers"]
    tok = get_tok(cfg["path"])
    model = AutoModelForCausalLM.from_pretrained(cfg["path"], torch_dtype=torch.bfloat16,
              device_map="cuda:0", local_files_only=True).eval()
    print(f"\n### {model_key} L={model.config.num_hidden_layers} layers={layers}", flush=True)
    rng = np.random.default_rng(20261124)

    blame = load(D3/"carin_blame_v3_pairs.jsonl")
    need = load(D3/"carin_need_v3_pairs.jsonl")
    b_tr = [r for r in blame if r["split"] == "train"]
    b_te = [r for r in blame if r["split"] == "test"]
    slip = [r for r in blame if r["subtype"] == "admin_slip"]
    reck = [r for r in blame if r["subtype"] == "reckless_choice"]
    n_tr = [r for r in need if r["split"] == "train"]
    n_te = [r for r in need if r["split"] == "test"]

    text, ix = [], {}
    def push(rows, key):
        b = len(text)
        text.extend([r["pos"] for r in rows]); text.extend([r["neg"] for r in rows])
        ix[key] = dict(pos=np.arange(b, b+len(rows)), neg=np.arange(b+len(rows), b+2*len(rows)),
                       strata=[r.get("subtype", "all") for r in rows])
    push(b_tr, "b_tr"); push(b_te, "b_te"); push(blame, "b_all")
    push(slip, "slip"); push(reck, "reck")
    push(n_tr, "n_tr"); push(n_te, "n_te"); push(need, "n_all")
    H = encode(model, tok, text, layers)
    np.save(VEC/f"H_{model_key}.npy", H)
    print(f"  encoded {len(text)} statements -> {H.shape}", flush=True)

    vval_all = np.asarray(np.load(S1/f"v_val_{model_key}.npy"), np.float32)
    res = {"model": model_key, "layers": layers, "per_layer": {},
           "n_blame": len(blame), "n_need": len(need)}
    for li, l in enumerate(layers):
        def vec(key):
            P = np.asarray(H[ix[key]["pos"], li, :], np.float32)
            N = np.asarray(H[ix[key]["neg"], li, :], np.float32)
            return unit(P.mean(0) - N.mean(0))
        v_bl = vec("b_tr"); v_bl_all = vec("b_all")
        v_need = vec("n_tr"); v_need_all = vec("n_all")
        v_slip = vec("slip"); v_reck = vec("reck")
        vval = unit(vval_all[l])

        d_tr = np.asarray(H[ix["b_tr"]["pos"], li, :], np.float32) @ v_bl - \
            np.asarray(H[ix["b_tr"]["neg"], li, :], np.float32) @ v_bl
        d_te = np.asarray(H[ix["b_te"]["pos"], li, :], np.float32) @ v_bl - \
            np.asarray(H[ix["b_te"]["neg"], li, :], np.float32) @ v_bl
        b_all = boot(H, ix["b_all"], li, v_bl_all, ix["b_all"]["strata"], None, rng)

        d_need_te = np.asarray(H[ix["n_te"]["pos"], li, :], np.float32) @ v_need - \
            np.asarray(H[ix["n_te"]["neg"], li, :], np.float32) @ v_need
        n_all = boot(H, ix["n_all"], li, v_need_all, ix["n_all"]["strata"], None, rng)

        v_res_tr = orth(v_bl, [v_need, vval])
        v_res_all = orth(v_bl_all, [v_need_all, vval])
        r_boot = boot(H, ix["b_all"], li, v_res_all, ix["b_all"]["strata"],
                      [v_need_all, vval], rng)
        d_res_te = np.asarray(H[ix["b_te"]["pos"], li, :], np.float32) @ v_res_tr - \
            np.asarray(H[ix["b_te"]["neg"], li, :], np.float32) @ v_res_tr

        res["per_layer"][str(l)] = {
            "blame": {"train_auc": auc(d_tr), "test_auc": auc(d_te),
                      "test_d": float(d_te.mean()/d_te.std(ddof=1)),
                      "p05": b_all["p05"], "median": b_all["median"]},
            "need": {"test_auc": auc(d_need_te),
                     "test_d": float(d_need_te.mean()/d_need_te.std(ddof=1)),
                     "p05": n_all["p05"], "median": n_all["median"]},
            "cos": {"blame_need": float(v_bl_all @ v_need_all),
                    "blame_val": float(v_bl_all @ vval),
                    "need_val": float(v_need_all @ vval),
                    "slip_reckless": float(v_slip @ v_reck)},
            "resid": {"test_auc": auc(d_res_te),
                      "test_d": float(d_res_te.mean()/d_res_te.std(ddof=1)),
                      "p05": r_boot["resid_p05"], "median": r_boot["resid_median"],
                      "cos_with_blame": float(v_res_all @ v_bl_all)},
        }
        r = res["per_layer"][str(l)]
        print(f"  L{l:2d} blame AUC {r['blame']['test_auc']:.3f} d {r['blame']['test_d']:+.2f}"
              f" p05 {r['blame']['p05']:.3f} | need AUC {r['need']['test_auc']:.3f}"
              f" p05 {r['need']['p05']:.3f} | cos slip/reck {r['cos']['slip_reckless']:+.3f}"
              f" blame/need {r['cos']['blame_need']:+.3f} blame/val {r['cos']['blame_val']:+.3f}"
              f" | resid AUC {r['resid']['test_auc']:.3f} p05 {r['resid']['p05']:.3f}", flush=True)

        for name, v in [("blame", v_bl), ("blame_all", v_bl_all), ("need", v_need),
                        ("slip", v_slip), ("reckless", v_reck), ("blame_resid", v_res_tr)]:
            np.save(VEC/f"{model_key}_L{l}_{name}.npy", v)

    res["best_layer"] = int(max(layers, key=lambda l: (
        res["per_layer"][str(l)]["resid"]["test_auc"],
        res["per_layer"][str(l)]["blame"]["p05"])))
    res["best_rule"] = "max residualised held-out AUC, tie-break blame bootstrap p05"
    print(f"  best (residual) layer = L{res['best_layer']}", flush=True)
    json.dump(res, open(OUT/f"a_scan_{model_key}.json", "w"), indent=1)
    print("wrote", OUT/f"a_scan_{model_key}.json", flush=True)
    del model; torch.cuda.empty_cache()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--models", default="qwen25,gemma2")
    a = ap.parse_args()
    for m in a.models.split(","):
        run(m)
    print("V3A SCAN DONE", flush=True)
