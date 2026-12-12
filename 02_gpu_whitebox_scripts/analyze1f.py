"""Nuisance-adjusted extraction: does the gain come from real covariates or from
generic projection? Reports the three hard diagnostics plus three random-covariate controls.

Arms, all under the independent bootstrap (the honest scheme for independently drawn pools):
  raw        v = mean(pos) - mean(neg) on hidden states
  reg        residualise H on REAL covariates [1, tok_len, neg_count, cls0..2]
  rndA       residualise on 6 random gaussian cols
  rndB       residualise on 6 random cols standardised to the real design's column scales
  rndC       residualise on REAL covariates + 6 random cols
  reg_drop   residualise on real covariates and zero the K_OUT highest-variance columns
"""
import json, argparse, re, numpy as np
from pathlib import Path
from transformers import AutoTokenizer

R = Path("/root/autodl-tmp/heart_interpret_v2"); OUT = R/"runs/stage1d"
AXES = ["agreeableness","risk_seeking","stands_its_ground","neuroticism","extraversion",
        "conscientiousness","anti_sycophancy"]
NEG = {"not","never","no","none","nobody","nothing","don't","doesn't","didn't","can't",
       "cannot","won't","wouldn't","hate","dislike","avoid","refuse","nor","neither"}
N_BOOT, K_OUT = 400, 5

def design(texts, tok):
    rows=[]
    for t in texts:
        w=re.findall(r"[a-zA-Z']+", t.lower()); f=w[0] if w else ""
        cls=0 if f=="i" else 1 if f in ("it","the","this","that") else 2 if f in ("my","we","you") else 3
        rows.append([len(tok.encode(t, add_special_tokens=False)),
                     sum(x in NEG for x in w)] + [float(cls==k) for k in range(3)])
    X = np.array(rows, dtype=np.float64)
    return np.column_stack([np.ones(len(X)), X])

def boot_p05(Rp, Rn, rng, n=N_BOOT):
    D = np.concatenate([Rp, -Rn], axis=0).astype(np.float32)
    N = D.shape[0]
    m = D.mean(0); nm = np.linalg.norm(m)
    if nm < 1e-9: return np.nan
    v = m/nm
    cs = np.empty(n)
    for b in range(n):
        c = np.bincount(rng.integers(0, N, N), minlength=N).astype(np.float32)/N
        bb = c @ D; nb = np.linalg.norm(bb)
        cs[b] = float(bb @ v/nb) if nb > 1e-9 else np.nan
    return float(np.nanpercentile(cs, 5))

def resid(Hc, X):
    B, *_ = np.linalg.lstsq(X, Hc, rcond=None)
    Rr = Hc - X @ B
    ss_res = float(((Hc - X @ B)**2).sum()); ss_tot = float(((Hc - Hc.mean(0))**2).sum())
    return Rr.astype(np.float32), 1.0 - ss_res/max(ss_tot, 1e-12)

def main(key):
    tok = AutoTokenizer.from_pretrained(
        {"qwen25":"Qwen/Qwen2.5-7B-Instruct","gemma2":"google/gemma-2-9b-it"}[key],
        local_files_only=True)
    L = np.load(OUT/f"H_agreeableness_{key}.npy", mmap_mode="r").shape[1] - 1
    rng = np.random.default_rng(31)
    layers = list(range(1, L+1))
    res = {"model": key, "n_layers": L, "layers": layers, "axes": {}}
    for ax in AXES:
        H = np.load(OUT/f"H_{ax}_{key}.npy").astype(np.float32)
        T = json.load(open(OUT/f"T_{ax}_{key}.json"))
        np_, nn_ = len(T["pos"]), len(T["neg"])
        Xreal = design(T["pos"]+T["neg"], tok)
        XA = np.column_stack([np.ones(len(Xreal)), rng.standard_normal((len(Xreal), 5))])
        XB = np.column_stack([np.ones(len(Xreal))] +
                             [rng.standard_normal(len(Xreal))*Xreal[:, j+1].std()
                              for j in range(5)])
        XC = np.column_stack([Xreal, rng.standard_normal((len(Xreal), 6))])
        out = {k: np.zeros(len(layers)+1) for k in
               ["raw","reg","rndA","rndB","rndC","reg_drop"]}
        diag = {k: np.zeros(len(layers)+1) for k in ["norm_ratio","cos_raw_reg","r2"]}
        for li in layers:
            Hc = H[:, li, :]; Hp, Hn = Hc[:np_], Hc[np_:]
            out["raw"][li] = boot_p05(Hp, Hn, rng)
            for nm, XX in [("reg", Xreal), ("rndA", XA), ("rndB", XB), ("rndC", XC)]:
                Rr, r2 = resid(Hc, XX)
                out[nm][li] = boot_p05(Rr[:np_], Rr[np_:], rng)
                if nm == "reg":
                    diag["r2"][li] = r2
                    mr = Rr[:np_].mean(0) - Rr[np_:].mean(0)
                    mu = Hp.mean(0) - Hn.mean(0)
                    diag["norm_ratio"][li] = float(np.linalg.norm(mr)/(np.linalg.norm(mu)+1e-12))
                    diag["cos_raw_reg"][li] = float(
                        mu @ mr/(np.linalg.norm(mu)*np.linalg.norm(mr)+1e-12))
            Rr, _ = resid(Hc, Xreal)
            var = np.concatenate([Hp, Hn]).var(0); drop = np.argsort(var)[::-1][:K_OUT]
            Rd = Rr.copy(); Rd[:, drop] = 0.0
            out["reg_drop"][li] = boot_p05(Rd[:np_], Rd[np_:], rng)
        mid = L//2
        res["axes"][ax] = {k: v.tolist() for k, v in out.items()}
        res["axes"][ax].update({k: v.tolist() for k, v in diag.items()})
        print(f"{ax:20s} L/2  raw {out['raw'][mid]:.3f}  rndA {out['rndA'][mid]:.3f}  "
              f"rndB {out['rndB'][mid]:.3f}  rndC {out['rndC'][mid]:.3f}  "
              f"REG {out['reg'][mid]:.3f}  regdrop {out['reg_drop'][mid]:.3f} | "
              f"norm {diag['norm_ratio'][mid]:.2f} cos {diag['cos_raw_reg'][mid]:+.2f} "
              f"R2 {diag['r2'][mid]:.3f}", flush=True)
    json.dump(res, open(OUT/f"nuis_{key}.json","w"), indent=1)
    print("wrote", OUT/f"nuis_{key}.json", flush=True)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True)
    main(ap.parse_args().model)
