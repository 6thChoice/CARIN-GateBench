"""Is the instability real, or an artefact of pooled (unstratified) bootstrap?

The pooled scheme resamples the signed pool [h_pos..., -h_neg...] with a single
multinomial, so a resample contains 500+-k positives and 500-+k negatives. That injects
k*(mu_pos+mu_neg)/500 = k*mu_global/500 into the resampled difference. With Gemma's
global mean norm in the hundreds and the trait difference in the tens, this alone can
destroy cosine stability.

Test four schemes at three depths per axis.
"""
import json, argparse, numpy as np
from pathlib import Path
OUT = Path("/root/autodl-tmp/heart_interpret_v2/runs/stage1d")
AXES = ["agreeableness","risk_seeking","neuroticism","extraversion"]
N = 400

def stats(Hp, Hn, rng):
    res = {}
    Np, Nn = len(Hp), len(Hn)
    Dp, Dn = Hp, Hn
    v = (Dp.mean(0) - Dn.mean(0)); v /= (np.linalg.norm(v) + 1e-12)
    def p05(fn):
        cs = []
        for _ in range(N):
            b = fn()
            nb = np.linalg.norm(b)
            if nb > 1e-9: cs.append(float(b @ v / nb))
        return float(np.percentile(cs, 5))
    # 1 pooled over signed concatenation (the buggy scheme)
    D = np.concatenate([Dp, -Dn], axis=0); n = len(D)
    res["pooled"] = p05(lambda: D[rng.integers(0, n, n)].mean(0))
    # 2 stratified: exactly Np positives and Nn negatives each draw
    res["stratified"] = p05(lambda: Dp[rng.integers(0, Np, Np)].mean(0)
                                  - Dn[rng.integers(0, Nn, Nn)].mean(0))
    # 3 globally centred, then pooled
    g = np.concatenate([Dp, Dn], axis=0).mean(0)
    Cp, Cn = Dp - g, Dn - g
    C = np.concatenate([Cp, -Cn], axis=0)
    res["centred_pooled"] = p05(lambda: C[rng.integers(0, n, n)].mean(0))
    # 4 globally centred, then stratified
    res["centred_stratified"] = p05(lambda: Cp[rng.integers(0, Np, Np)].mean(0)
                                          - Cn[rng.integers(0, Nn, Nn)].mean(0))
    res["_mu_global"] = float(np.linalg.norm(g))
    res["_v_norm"] = float(np.linalg.norm(Dp.mean(0) - Dn.mean(0)))
    return res

def main(key):
    L = np.load(OUT/f"H_agreeableness_{key}.npy", mmap_mode="r").shape[1] - 1
    rng = np.random.default_rng(5)
    for ax in AXES:
        H = np.load(OUT/f"H_{ax}_{key}.npy").astype(np.float32)
        T = json.load(open(OUT/f"T_{ax}_{key}.json"))
        np_, nn_ = len(T["pos"]), len(T["neg"])
        print(f"\n=== {ax}  ({key}, {np_} vs {nn_})", flush=True)
        for li in [L//2, L-3, L-1]:
            r = stats(H[:np_, li, :], H[np_:np_+nn_, li, :], rng)
            print(f"  L{li:<3d} ||mu_global||={r['_mu_global']:8.1f} ||v||={r['_v_norm']:7.1f}"
                  f" | pooled {r['pooled']:.3f}  stratified {r['stratified']:.3f}"
                  f"  centred_pooled {r['centred_pooled']:.3f}"
                  f"  centred_strat {r['centred_stratified']:.3f}", flush=True)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True)
    main(ap.parse_args().model)
