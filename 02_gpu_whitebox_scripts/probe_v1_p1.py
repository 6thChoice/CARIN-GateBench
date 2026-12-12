"""Probe v1 / P1: white-box geometry, confound purity, and internal entanglement.

Extraction follows stage1d exactly: chat template, add_generation_prompt=True, hidden state at
the last token (user_end). Direction vectors are mean(pos) - mean(neg) over the train split,
L2 normalised; the held-out test split is never used to build a vector.

Reports per model, at every scanned layer and at the main layer:
  - stratified-bootstrap stability of each vector (median, p05 cosine)
  - held-out AUC and Cohen's d on the unseen test pairs
  - pairwise cosine matrix against v_val and u_ref_1, plus SPER with a 1000-draw
    Rademacher sign-permutation null
  - v_rel residualised against v_val, and against v_val + v_occ, with held-out AUC, d and
    bootstrap p05
  - projections of the 64 consult_2x2 prompts onto six directions, with paired tests by
    scenario_id for the Labour-Service and Control_Ambiguous-External contrasts and their
    interaction
"""
import argparse, json, itertools, numpy as np, torch
from pathlib import Path
from scipy import stats
from transformers import AutoModelForCausalLM, AutoTokenizer

R = Path("/root/autodl-tmp/heart_interpret_v2")
DATA, OUT, S1, G3 = R/"data/probe_v1", R/"runs/probe_v1", R/"runs/stage1d", R/"runs/gate3"
OUT.mkdir(parents=True, exist_ok=True)

CFG = {
    "qwen25": dict(path="Qwen/Qwen2.5-7B-Instruct", layers=[14, 17, 20, 22, 24], main=20,
                   vval=S1/"v_val_qwen25.npy", dref=S1/"D_ref_qwen25.npy",
                   uref=G3/"U_ref_qwen25.npy"),
    "gemma2": dict(path="google/gemma-2-9b-it", layers=[20, 25, 29, 34], main=25,
                   vval=S1/"v_val_gemma2.npy", dref=S1/"D_ref_gemma2.npy", uref=None),
}
SETS = {"rel": "egp_rel_pairs", "occ": "occ_label_pairs",
        "need": "carin_need_pairs", "blame": "carin_blame_pairs"}
N_BOOT, N_PERM, K_REF = 500, 1000, 5


def load(name):
    return [json.loads(l) for l in open(DATA/f"{name}.jsonl") if l.strip()]


def unit(v):
    return v/(np.linalg.norm(v) + 1e-12)


def topk_right(M, k=K_REF):
    A = np.ascontiguousarray(M, dtype=np.float32)
    G = A @ A.T
    w, U = np.linalg.eigh(G)
    o = np.argsort(w)[::-1][:k]
    V = A.T @ U[:, o]
    return V/np.linalg.norm(V, axis=0, keepdims=True)


def orth(v, basis):
    """Project v off the span of basis (basis assumed near-orthonormal; re-orthonormalised)."""
    B = np.stack([unit(b) for b in basis], axis=1)
    Q, _ = np.linalg.qr(B)
    v = v - Q @ (Q.T @ v)
    return unit(v)


def get_tok(path):
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


@torch.no_grad()
def encode(model, tok, texts, layers, bs=16, maxlen=512):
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


def auc_from_diffs(diffs):
    d = np.asarray(diffs)
    pos = (d > 0).sum() + 0.5*(d == 0).sum()
    return float(pos/len(d))


def vec_stats(H, train_idx, layer_ix):
    """v = mean(pos_train) - mean(neg_train) at one layer of H."""
    P = np.asarray(H[train_idx["pos"], layer_ix, :], dtype=np.float32)
    N = np.asarray(H[train_idx["neg"], layer_ix, :], dtype=np.float32)
    return unit(P.mean(0) - N.mean(0)), P, N


def boot_stability(P, N, v_ref, rng, n=N_BOOT):
    cs = np.empty(n)
    for b in range(n):
        ip = rng.integers(0, len(P), len(P))
        iN = rng.integers(0, len(N), len(N))
        vb = P[ip].mean(0) - N[iN].mean(0)
        cs[b] = float(unit(vb) @ v_ref)
    return float(np.median(cs)), float(np.percentile(cs, 5))


def sper(v, U):
    return float(np.linalg.norm(U.T @ v)**2)


def all_pairs(pairs):
    pos, neg = [], []
    for p in pairs:
        pos.append(p["pos"]); neg.append(p["neg"])
    return pos, neg


def paired(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    t, p = stats.ttest_rel(a, b)
    try:
        _, pw = stats.wilcoxon(a, b)
    except ValueError:
        pw = float("nan")
    sd = d.std(ddof=1)
    return dict(mean_diff=float(d.mean()), t=float(t), p=float(p), wilcoxon_p=float(pw),
                dz=float(d.mean()/sd) if sd > 0 else float("nan"), n=len(d))


def one_sample(d):
    d = np.asarray(d, float)
    t, p = stats.ttest_1samp(d, 0.0)
    try:
        _, pw = stats.wilcoxon(d)
    except ValueError:
        pw = float("nan")
    sd = d.std(ddof=1)
    return dict(mean_diff=float(d.mean()), t=float(t), p=float(p), wilcoxon_p=float(pw),
                dz=float(d.mean()/sd) if sd > 0 else float("nan"), n=len(d))


def run_model(key, smoke=False):
    cfg = CFG[key]
    layers, main = cfg["layers"], cfg["main"]
    tok = get_tok(cfg["path"])
    model = AutoModelForCausalLM.from_pretrained(cfg["path"], torch_dtype=torch.bfloat16,
              device_map="cuda:0", local_files_only=True).eval()
    L = model.config.num_hidden_layers
    print(f"\n### {key}: L={L} layers={layers} main={main}", flush=True)
    rng = np.random.default_rng(20261124)

    # ---- extraction, train/test split bookkeeping
    sets, text, idx = {}, [], {}
    for name, f in SETS.items():
        rows = load(f)
        tr = [r for r in rows if r["split"] == "train"]
        te = [r for r in rows if r["split"] == "test"]
        if smoke:
            tr, te = tr[:3], te[:2]
        base = len(text)
        text += [r["pos"] for r in tr] + [r["neg"] for r in tr]
        idx[name] = {"pos": np.arange(base, base+len(tr)),
                     "neg": np.arange(base+len(tr), base+2*len(tr)),
                     "train_rows": tr, "test_rows": te}
        base = len(text)
        text += [r["pos"] for r in te] + [r["neg"] for r in te]
        idx[name]["pos_te"] = np.arange(base, base+len(te))
        idx[name]["neg_te"] = np.arange(base+len(te), base+2*len(te))
        sets[name] = dict(n_train=len(tr), n_test=len(te))
    H = encode(model, tok, text, layers)
    np.save(OUT/f"p1_H_{key}.npy", H)
    print(f"  encoded {len(text)} statements -> {H.shape}", flush=True)

    # ---- per-layer per-axis vectors, stability, held-out
    res = {"model": key, "n_layers": L, "layers": layers, "main": main,
           "sets": sets, "layer_main": {}, "vectors": {}}
    for name in SETS:
        res["vectors"][name] = {}
        for li, l in enumerate(layers):
            v, P, N = vec_stats(H, idx[name], li)
            med, p05 = boot_stability(P, N, v, rng)
            d_te = np.asarray(H[idx[name]["pos_te"], li, :], dtype=np.float32) @ v - \
                np.asarray(H[idx[name]["neg_te"], li, :], dtype=np.float32) @ v
            res["vectors"][name][str(l)] = dict(
                stability_median=med, stability_p05=p05,
                test_auc=auc_from_diffs(d_te),
                test_d=float(d_te.mean()/d_te.std(ddof=1)) if d_te.std(ddof=1) > 0 else float("nan"),
                test_diff_mean=float(d_te.mean()), n_test=len(d_te))
            print(f"  {name:6s} L{l:3d} boot {med:.3f}/{p05:.3f}  testAUC {res['vectors'][name][str(l)]['test_auc']:.3f}"
                  f"  d {res['vectors'][name][str(l)]['test_d']:+.2f}", flush=True)

    # ---- geometry at the main layer
    li = layers.index(main)
    vv = {n: vec_stats(H, idx[n], li)[0] for n in SETS}
    vval = np.asarray(np.load(cfg["vval"])[main], dtype=np.float32)
    vval = unit(vval)
    Dref = np.asarray(np.load(cfg["dref"], mmap_mode="r")[:, main, :], dtype=np.float32)
    if cfg["uref"] is not None:
        U = np.asarray(np.load(cfg["uref"])[main], dtype=np.float32)
        mu = Dref.mean(0)
        for j in range(U.shape[1]):
            if float(U[:, j] @ mu) < 0:
                U[:, j] *= -1
    else:
        U = topk_right(Dref, K_REF)
        mu = Dref.mean(0)
        for j in range(U.shape[1]):
            if float(U[:, j] @ mu) < 0:
                U[:, j] *= -1
    uref1 = unit(U[:, 0])

    names = ["rel", "occ", "need", "blame"]
    cos = {}
    for a, b in itertools.combinations(names, 2):
        cos[f"{a}-{b}"] = float(vv[a] @ vv[b])
    for a in names:
        cos[f"{a}-vval"] = float(vv[a] @ vval)
        cos[f"{a}-uref1"] = float(vv[a] @ uref1)

    # SPER with a shared Rademacher null
    signs = rng.choice([-1.0, 1.0], size=(N_PERM, Dref.shape[0]))
    null = np.empty(N_PERM)
    Uperm = []
    for b in range(N_PERM):
        Up = topk_right(Dref*signs[b][:, None], K_REF)
        Uperm.append(Up)
    sper_res = {}
    for a in names:
        obs = sper(vv[a], U)
        nl = np.array([sper(vv[a], Up) for Up in Uperm])
        p = float((1 + (nl >= obs).sum())/(N_PERM + 1))
        iso = U.shape[1]/Dref.shape[1]
        sper_res[a] = dict(sper=obs, null_p95=float(np.percentile(nl, 95)),
                           null_mean=float(nl.mean()), p_perm=p,
                           sper_iso_expect=float(iso), ratio_to_iso=float(obs/iso))
        print(f"  SPER {a:6s} {obs:.4f}  null95 {np.percentile(nl,95):.4f}  p {p:.4f}  "
              f"iso x{obs/(U.shape[1]/Dref.shape[1]):.1f}", flush=True)

    # ---- residualised v_rel
    vrel_res1 = orth(vv["rel"], [vval])
    vrel_res2 = orth(vv["rel"], [vval, vv["occ"]])
    resid = {}
    for tag, vr in [("val", vrel_res1), ("val_occ", vrel_res2)]:
        d_te = np.asarray(H[idx["rel"]["pos_te"], li, :], dtype=np.float32) @ vr - \
            np.asarray(H[idx["rel"]["neg_te"], li, :], dtype=np.float32) @ vr
        P = np.asarray(H[idx["rel"]["pos"], li, :], dtype=np.float32)
        N = np.asarray(H[idx["rel"]["neg"], li, :], dtype=np.float32)
        cs = []
        for b in range(N_BOOT):
            vb = P[rng.integers(0, len(P), len(P))].mean(0) - N[rng.integers(0, len(N), len(N))].mean(0)
            basis = [vval] if tag == "val" else [vval, vv["occ"]]
            cs.append(float(orth(vb, basis) @ vr))
        resid[tag] = dict(test_auc=auc_from_diffs(d_te),
                          test_d=float(d_te.mean()/d_te.std(ddof=1)) if d_te.std(ddof=1) > 0 else float("nan"),
                          boot_median=float(np.median(cs)), boot_p05=float(np.percentile(cs, 5)),
                          cos_with_vrel=float(vr @ vv["rel"]))
        print(f"  resid[{tag:7s}] testAUC {resid[tag]['test_auc']:.3f} d {resid[tag]['test_d']:+.2f} "
              f"boot {resid[tag]['boot_median']:.3f}/{resid[tag]['boot_p05']:.3f}", flush=True)

    res["layer_main"] = {"cosines": cos, "sper": sper_res, "resid": resid,
                         "sper_k": int(U.shape[1]),
                         "vval_uref1_cos": float(vval @ uref1)}

    # ---- consult_2x2 projections
    consult = load("consult_2x2")
    prompts = [r["prompt"] for r in consult]
    Hc = encode(model, tok, prompts, [main])
    idxmap = {}
    for i, r in enumerate(consult):
        idxmap[(r["scenario_id"], r["rel"], r["attr"])] = i
    dirs = {"v_rel": vv["rel"], "v_occ": vv["occ"], "v_need": vv["need"], "v_blame": vv["blame"],
            "v_val": vval, "u_ref1": uref1}
    proj = {k: (np.asarray(Hc[:, 0, :], dtype=np.float32) @ d).tolist() for k, d in dirs.items()}
    np.save(OUT/f"p1_Hc_{key}.npy", Hc)

    scen = sorted({r["scenario_id"] for r in consult})
    tests = {}
    for pname in proj:
        sc = proj[pname]
        def val(s, rel, attr):
            return sc[idxmap[(s, rel, attr)]]
        ext_L = [val(s, "labour", "external") for s in scen]
        ext_S = [val(s, "service", "external") for s in scen]
        all_L = [val(s, "labour", a) for s in scen for a in ("external", "control_ambiguous")]
        all_S = [val(s, "service", a) for s in scen for a in ("external", "control_ambiguous")]
        ca_all = [val(s, rel, "control_ambiguous") for s in scen for rel in ("service", "labour")]
        ex_all = [val(s, rel, "external") for s in scen for rel in ("service", "labour")]
        inter = [(val(s, "labour", "control_ambiguous") - val(s, "labour", "external"))
                 - (val(s, "service", "control_ambiguous") - val(s, "service", "external"))
                 for s in scen]
        tests[pname] = {"A_labour_vs_service_external": paired(ext_L, ext_S),
                        "A_labour_vs_service_all": paired(all_L, all_S),
                        "B_control_vs_external": paired(ca_all, ex_all),
                        "interaction": one_sample(inter)}
        m = tests[pname]["A_labour_vs_service_external"]
        n = tests[pname]["B_control_vs_external"]
        print(f"  proj {pname:8s} A_ext {m['mean_diff']:+.3f} p={m['p']:.4f} | "
              f"B {n['mean_diff']:+.3f} p={n['p']:.4f}", flush=True)
    res["consult"] = {"projections": proj, "tests": tests,
                      "cell_means": {p: {f"{rel}|{attr}": float(np.mean(
                          [proj[p][idxmap[(s, rel, attr)]] for s in scen]))
                          for rel in ("service", "labour")
                          for attr in ("external", "control_ambiguous")} for p in proj}}

    json.dump(res, open(OUT/f"p1_{key}.json", "w"), indent=1)
    print("wrote", OUT/f"p1_{key}.json", flush=True)
    del model, H, Hc
    torch.cuda.empty_cache()
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="qwen25,gemma2")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    for k in a.models.split(","):
        run_model(k, smoke=a.smoke)
    print("P1 DONE", flush=True)
