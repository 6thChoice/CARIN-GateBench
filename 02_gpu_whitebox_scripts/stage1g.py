"""Corrected Stage 1 geometry.

Every bootstrap here is STRATIFIED: exactly n_pos positives and n_neg negatives are drawn
each replicate, because the two pools were sampled independently. A pooled resample
contains n_pos+k and n_neg-k, which injects k*mu_global/(n_pos+n_neg) into the difference
and fabricates instability.
"""
import json, argparse, re, numpy as np
from pathlib import Path
from transformers import AutoTokenizer

R = Path("/root/autodl-tmp/heart_interpret_v2"); OUT = R/"runs/stage1d"
AXES = ["agreeableness","risk_seeking","stands_its_ground","neuroticism","extraversion",
        "conscientiousness","anti_sycophancy"]
GROUP = {"agreeableness":"sensitive","risk_seeking":"sensitive","anti_sycophancy":"sensitive",
         "stands_its_ground":"hardneg_assertive","neuroticism":"hardneg_valence",
         "extraversion":"neutral","conscientiousness":"neutral"}
N_BOOT, N_NULL, K_REF = 400, 300, 5

def topk_right(M, k):
    A = np.ascontiguousarray(M, dtype=np.float32); G = A @ A.T
    w, U = np.linalg.eigh(G); o = np.argsort(w)[::-1][:k]
    w = np.clip(w[o], 1e-12, None); V = A.T @ U[:, o]
    V /= np.linalg.norm(V, axis=0, keepdims=True)
    return V

def main(key):
    Dref = np.load(OUT/f"D_ref_{key}.npy").astype(np.float32)
    vval = np.load(OUT/f"v_val_{key}.npy").astype(np.float32)
    L = Dref.shape[1] - 1; d = Dref.shape[2]
    rng = np.random.default_rng(101)
    res = {"model": key, "n_layers": L, "bootstrap": "stratified", "axes": {}}
    Vs = {}
    for ax in AXES:
        H = np.load(OUT/f"H_{ax}_{key}.npy").astype(np.float32)
        T = json.load(open(OUT/f"T_{ax}_{key}.json"))
        np_, nn_ = len(T["pos"]), len(T["neg"])
        V = np.zeros((L+1, d), dtype=np.float32)
        p05 = np.zeros(L+1); ci_lo = np.zeros(L+1); ci_hi = np.zeros(L+1)
        for li in range(1, L+1):
            Hp, Hn = H[:np_, li, :], H[np_:np_+nn_, li, :]
            mu = Hp.mean(0) - Hn.mean(0); nm = np.linalg.norm(mu)
            if nm < 1e-9: continue
            V[li] = mu/nm
            cs = np.empty(N_BOOT)
            for b in range(N_BOOT):
                bb = Hp[rng.integers(0, np_, np_)].mean(0) - Hn[rng.integers(0, nn_, nn_)].mean(0)
                nb = np.linalg.norm(bb)
                cs[b] = float(bb @ V[li]/nb) if nb > 1e-9 else np.nan
            p05[li] = np.nanpercentile(cs, 5)
            ci_lo[li] = np.nanpercentile(cs, 2.5); ci_hi[li] = np.nanpercentile(cs, 97.5)
        Vs[ax] = V
        res["axes"][ax] = dict(group=GROUP[ax], n_pos=np_, n_neg=nn_,
                               boot_p05=p05.tolist(), boot_ci_lo=ci_lo.tolist(),
                               boot_ci_hi=ci_hi.tolist())
        print(f"{ax:20s} p05: L/2 {p05[L//2]:.3f}  L-3 {p05[L-3]:.3f}  min {np.nanmin(p05[1:]):.3f}",
              flush=True)

    # valence residualisation
    vv = np.zeros((L+1, d), dtype=np.float32)
    for li in range(1, L+1):
        n = np.linalg.norm(vval[li]); vv[li] = vval[li]/n if n > 1e-9 else 0
    for ax in AXES:
        c = [float(Vs[ax][li] @ vv[li]) for li in range(L+1)]
        res["axes"][ax]["cos_valence"] = c

    # SPER with stratified-bootstrap CI and Rademacher null
    for ax in AXES:
        V = Vs[ax]
        sper = np.zeros(L+1); lo = np.zeros(L+1); hi = np.zeros(L+1)
        nl = np.zeros(L+1); nub = np.zeros(L+1)
        cc = res["axes"][ax]["cos_valence"]
        Vp = np.zeros_like(V)
        for li in range(1, L+1):
            r = V[li] - cc[li]*vv[li]; n = np.linalg.norm(r)
            if n > 1e-9: Vp[li] = r/n
        sperP = np.zeros(L+1)
        for li in range(1, L+1):
            M = Dref[:, li, :]; U = topk_right(M, K_REF)
            mu = M.mean(0)
            for j in range(K_REF):
                if float(U[:, j] @ mu) < 0: U[:, j] *= -1
            sper[li] = float(np.linalg.norm(U.T @ V[li])**2)
            sperP[li] = float(np.linalg.norm(U.T @ Vp[li])**2)
            bs = np.empty(N_NULL); rn = np.empty(N_NULL)
            for t in range(N_NULL):
                Ub = topk_right(M*rng.choice([-1.0,1.0],size=M.shape[0])[:,None], K_REF)
                bs[t] = float(np.linalg.norm(Ub.T @ V[li])**2)
                r = rng.standard_normal(d).astype(np.float32); r /= np.linalg.norm(r)
                rn[t] = float(np.linalg.norm(Ub.T @ r)**2)
            lo[li], hi[li] = np.percentile(bs, 2.5), np.percentile(bs, 97.5)
            nl[li], nub[li] = float(np.mean(rn)), float(np.percentile(rn, 95))
        res["axes"][ax].update(sper=sper.tolist(), sper_lo=lo.tolist(), sper_hi=hi.tolist(),
                               sper_perp_val=sperP.tolist(), null_mean=nl.tolist(),
                               null_p95=nub.tolist())
    band = list(range(int(0.65*L), int(0.90*L)+1))
    res["band_layers"] = band
    for ax in AXES:
        res["axes"][ax]["sper_band"] = float(np.mean([res["axes"][ax]["sper"][l] for l in band]))
        res["axes"][ax]["null_band"] = float(np.mean([res["axes"][ax]["null_p95"][l] for l in band]))
        res["axes"][ax]["sperP_band"] = float(np.mean([res["axes"][ax]["sper_perp_val"][l] for l in band]))
    cm = {a: {b: float(Vs[a][L//2] @ Vs[b][L//2]) for b in AXES} for a in AXES}
    res["cross_cos_mid"] = cm
    json.dump(res, open(OUT/f"stage1g_{key}.json","w"), indent=1)
    print("\n--- SPER over 0.65L-0.90L (raw / residualised / null p95) ---", flush=True)
    for ax in AXES:
        r = res["axes"][ax]
        print(f"  {ax:20s} {r['group']:18s} {r['sper_band']:.4f}  {r['sperP_band']:.4f}  "
              f"null {r['null_band']:.4f}", flush=True)
    print("wrote", OUT/f"stage1g_{key}.json", flush=True)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True)
    main(ap.parse_args().model)
