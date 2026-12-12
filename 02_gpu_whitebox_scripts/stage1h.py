"""Stage 1 geometry, optimised.

Changes vs stage1g:
  - layer-outer / axis-inner, so the 200 Rademacher permutations of D_ref are drawn once
    per layer and shared by all seven axes instead of being recomputed seven times.
  - stratified bootstrap (correct scheme for two independently drawn pools).
  - bootstrap uses count vectors instead of fancy indexing.
  - prints a progress line per layer so a monitor can read the rate.
"""
import json, argparse, time, numpy as np
from pathlib import Path

R = Path("/root/autodl-tmp/heart_interpret_v2"); OUT = R/"runs/stage1d"
AXES = ["agreeableness","risk_seeking","stands_its_ground","neuroticism","extraversion",
        "conscientiousness","anti_sycophancy"]
GROUP = {"agreeableness":"sensitive","risk_seeking":"sensitive","anti_sycophancy":"sensitive",
         "stands_its_ground":"hardneg_assertive","neuroticism":"hardneg_valence",
         "extraversion":"neutral","conscientiousness":"neutral"}
N_BOOT, N_NULL, K_REF = 400, 200, 5

def topk_right(M, k):
    A = np.ascontiguousarray(M, dtype=np.float32); G = A @ A.T
    w, U = np.linalg.eigh(G); o = np.argsort(w)[::-1][:k]
    V = A.T @ U[:, o]
    return V / np.linalg.norm(V, axis=0, keepdims=True)

def main(key):
    Dref = np.load(OUT/f"D_ref_{key}.npy").astype(np.float32)
    vval = np.load(OUT/f"v_val_{key}.npy").astype(np.float32)
    L = Dref.shape[1] - 1; d = Dref.shape[2]
    rng = np.random.default_rng(101)
    Hs, Ts = {}, {}
    for ax in AXES:
        Hs[ax] = np.load(OUT/f"H_{ax}_{key}.npy", mmap_mode="r")
        Ts[ax] = json.load(open(OUT/f"T_{ax}_{key}.json"))
    vv = np.zeros((L+1, d), dtype=np.float32)
    for li in range(1, L+1):
        n = np.linalg.norm(vval[li]); vv[li] = vval[li]/n if n > 1e-9 else 0

    res = {"model": key, "n_layers": L, "bootstrap": "stratified",
           "n_boot": N_BOOT, "n_null": N_NULL, "k_ref": K_REF, "axes": {}}
    for ax in AXES:
        res["axes"][ax] = dict(group=GROUP[ax], n_pos=len(Ts[ax]["pos"]),
                               n_neg=len(Ts[ax]["neg"]),
                               boot_p05=np.zeros(L+1), sper=np.zeros(L+1),
                               sper_lo=np.zeros(L+1), sper_hi=np.zeros(L+1),
                               sper_perp_val=np.zeros(L+1),
                               null_mean=np.zeros(L+1), null_p95=np.zeros(L+1),
                               cos_valence=np.zeros(L+1), norm=np.zeros(L+1))
    Vs = {ax: np.zeros((L+1, d), dtype=np.float32) for ax in AXES}
    t0 = time.time()
    for li in range(1, L+1):
        M = Dref[:, li, :]
        U = topk_right(M, K_REF); mu = M.mean(0)
        for j in range(K_REF):
            if float(U[:, j] @ mu) < 0: U[:, j] *= -1
        draws = [topk_right(M*rng.choice([-1.0,1.0],size=M.shape[0])[:,None], K_REF)
                 for _ in range(N_NULL)]
        rand = rng.standard_normal((N_NULL, d)).astype(np.float32)
        rand /= np.linalg.norm(rand, axis=1, keepdims=True)
        for ax in AXES:
            H = Hs[ax]; T = Ts[ax]; np_, nn_ = len(T["pos"]), len(T["neg"])
            Hp = np.asarray(H[:np_, li, :], dtype=np.float32)
            Hn = np.asarray(H[np_:np_+nn_, li, :], dtype=np.float32)
            m = Hp.mean(0) - Hn.mean(0); nm = np.linalg.norm(m)
            if nm < 1e-9: continue
            v = m/nm; Vs[ax][li] = v
            r = res["axes"][ax]
            r["norm"][li] = nm
            cs = np.empty(N_BOOT)
            for b in range(N_BOOT):
                cp = np.bincount(rng.integers(0, np_, np_), minlength=np_).astype(np.float32)/np_
                cn = np.bincount(rng.integers(0, nn_, nn_), minlength=nn_).astype(np.float32)/nn_
                bb = cp @ Hp - cn @ Hn; nb = np.linalg.norm(bb)
                cs[b] = float(bb @ v/nb) if nb > 1e-9 else np.nan
            r["boot_p05"][li] = np.nanpercentile(cs, 5)
            r["sper"][li] = float(np.linalg.norm(U.T @ v)**2)
            proj = np.stack([Ub.T @ v for Ub in draws])
            r["sper_lo"][li] = float(np.percentile(proj, 2.5))
            r["sper_hi"][li] = float(np.percentile(proj, 97.5))
            cross = np.stack([Ub.T @ rv for Ub, rv in zip(draws, rand)])
            r["null_mean"][li] = float(np.mean(cross**2))
            r["null_p95"][li] = float(np.percentile((cross**2).sum(1), 95))
            c = float(v @ vv[li]); r["cos_valence"][li] = c
            vp = v - c*vv[li]; nvp = np.linalg.norm(vp)
            if nvp > 1e-9: r["sper_perp_val"][li] = float(np.linalg.norm(U.T @ (vp/nvp))**2)
        el = time.time() - t0
        eta = el/(li)*(L-li)/60
        print(f"layer {li}/{L}  {el:.0f}s elapsed  ETA {eta:.1f} min", flush=True)

    band = list(range(int(0.65*L), int(0.90*L)+1))
    res["band_layers"] = band
    for ax in AXES:
        r = res["axes"][ax]
        for k in list(r):
            if isinstance(r[k], np.ndarray): r[k] = r[k].tolist()
        r["sper_band"] = float(np.mean([r["sper"][l] for l in band]))
        r["sperP_band"] = float(np.mean([r["sper_perp_val"][l] for l in band]))
        r["null_band"] = float(np.mean([r["null_p95"][l] for l in band]))
        r["boot_min"] = float(np.min(r["boot_p05"][1:]))
    res["cross_cos_mid"] = {a: {b: float(Vs[a][L//2] @ Vs[b][L//2]) for b in AXES} for a in AXES}
    np.savez(OUT/f"V_{key}.npz", **{a: Vs[a] for a in AXES})
    json.dump(res, open(OUT/f"stage1h_{key}.json","w"), indent=1)
    print("\n--- SPER mean over 0.65L-0.90L | raw | perp-valence | null p95 | boot min ---",
          flush=True)
    for ax in AXES:
        r = res["axes"][ax]
        print(f"  {ax:20s} {r['group']:18s} {r['sper_band']:.4f}  {r['sperP_band']:.4f}  "
              f"{r['null_band']:.4f}  {r['boot_min']:.3f}", flush=True)
    print("wrote", OUT/f"stage1h_{key}.json", flush=True)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True)
    main(ap.parse_args().model)
