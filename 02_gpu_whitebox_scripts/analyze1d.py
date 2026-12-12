"""CPU-only analysis on cached activations: matched pairs, outlier-dim suppression,
joint bootstrap/permutation null, SPER confidence bands."""
import json, argparse, re, numpy as np
from pathlib import Path
from scipy.optimize import linear_sum_assignment
from transformers import AutoTokenizer

R = Path("/root/autodl-tmp/heart_interpret_v2"); OUT = R/"runs/stage1d"
N_BOOT, N_NULL, K_REF, K_OUT = 500, 500, 5, 5
AXES = ["agreeableness","risk_seeking","stands_its_ground","neuroticism","extraversion",
        "conscientiousness","anti_sycophancy"]
GROUP = {"agreeableness":"sensitive","risk_seeking":"sensitive","anti_sycophancy":"sensitive",
         "stands_its_ground":"hardneg_assertive","neuroticism":"hardneg_valence",
         "extraversion":"neutral","conscientiousness":"neutral"}
NEG = {"not","never","no","none","nobody","nothing","don't","doesn't","didn't","can't",
       "cannot","won't","wouldn't","hate","dislike","avoid","refuse","nor","neither"}

def topk_right(M, k):
    A = np.ascontiguousarray(M, dtype=np.float32); G = A @ A.T
    w, U = np.linalg.eigh(G); o = np.argsort(w)[::-1][:k]
    w = np.clip(w[o], 1e-12, None); V = A.T @ U[:, o]
    V /= np.linalg.norm(V, axis=0, keepdims=True)
    return V

def feats(texts, tok):
    out = []
    for t in texts:
        w = re.findall(r"[a-zA-Z']+", t.lower())
        first = w[0] if w else ""
        cls = 0 if first == "i" else 1 if first in ("it","the","this","that") else \
              2 if first in ("my","we","you") else 3
        out.append([len(tok.encode(t, add_special_tokens=False)),
                    sum(x in NEG for x in w), cls])
    return np.array(out, dtype=np.float32)

def match(Fp, Fn):
    C = (np.abs(Fp[:,None,0]-Fn[None,:,0]) * 1.0 +
         np.abs(Fp[:,None,1]-Fn[None,:,1]) * 3.0 +
         (Fp[:,None,2] != Fn[None,:,2]) * 2.0)
    r, c = linear_sum_assignment(C)
    return r, c, C[r, c]

def boot_cos(D, v, rng, n=N_BOOT):
    cs = []
    for _ in range(n):
        b = D[rng.integers(0, len(D), len(D))].mean(0)
        nb = np.linalg.norm(b)
        if nb > 1e-9: cs.append(float(b @ v / nb))
    return np.array(cs)

def main(key):
    tok = AutoTokenizer.from_pretrained(
        {"qwen25":"Qwen/Qwen2.5-7B-Instruct","gemma2":"google/gemma-2-9b-it"}[key],
        local_files_only=True)
    Dref = np.load(OUT/f"D_ref_{key}.npy").astype(np.float32)
    vval = np.load(OUT/f"v_val_{key}.npy").astype(np.float32)
    L = Dref.shape[1] - 1; d = Dref.shape[2]
    rng = np.random.default_rng(2026)
    res = {"model": key, "n_layers": L, "k_out": K_OUT, "k_ref": K_REF, "axes": {}}

    Vraw, Vout = {}, {}
    for ax in AXES:
        H = np.load(OUT/f"H_{ax}_{key}.npy").astype(np.float32)
        T = json.load(open(OUT/f"T_{ax}_{key}.json"))
        np_, nn_ = len(T["pos"]), len(T["neg"])
        Hp, Hn = H[:np_], H[np_:np_+nn_]
        Fp, Fn = feats(T["pos"], tok), feats(T["neg"], tok)
        r, c, cost = match(Fp, Fn)
        print(f"{ax}: matched {len(r)} pairs, mean cost {cost.mean():.2f}, "
              f"|dtok| {np.abs(Fp[r,0]-Fn[c,0]).mean():.1f}", flush=True)
        Dmatch = np.stack([Hp[r[i]] - Hn[c[i]] for i in range(len(r))])

        # paired vs unpaired direction at each layer, plus outlier suppression
        Vr = np.zeros((L+1, d)); Vo = np.zeros((L+1, d))
        bootM = np.zeros(L+1); bootU = np.zeros(L+1); bootO = np.zeros(L+1)
        for li in range(1, L+1):
            mu = Dmatch[:, li, :].mean(0)
            Vr[li] = mu / (np.linalg.norm(mu) + 1e-12)
            Vu = Hp[:, li, :].mean(0) - Hn[:, li, :].mean(0)
            bootU[li] = np.percentile(boot_cos(
                np.concatenate([Hp[:,li,:], -Hn[:,li,:]]), Vu/(np.linalg.norm(Vu)+1e-12), rng), 5)
            bootM[li] = np.percentile(boot_cos(Dmatch[:, li, :], Vr[li], rng), 5)
            var = np.concatenate([Hp[:,li,:], Hn[:,li,:]]).var(0)
            drop = np.argsort(var)[::-1][:K_OUT]
            Dm = Dmatch[:, li, :].copy(); Dm[:, drop] = 0.0
            mo = Dm.mean(0); Vo[li] = mo / (np.linalg.norm(mo) + 1e-12)
            bootO[li] = np.percentile(boot_cos(Dm, Vo[li], rng), 5)
        Vraw[ax] = Vr; Vout[ax] = Vo
        mid = L//2
        res["axes"][ax] = dict(group=GROUP[ax], n_pairs=int(len(r)),
                               match_cost=float(cost.mean()),
                               dtok=float(np.abs(Fp[r,0]-Fn[c,0]).mean()),
                               boot_p05_unpaired=bootU.tolist(),
                               boot_p05_matched=bootM.tolist(),
                               boot_p05_matched_outdrop=bootO.tolist())
        print(f"  {ax}: p05 L/2 unpaired {bootU[mid]:.3f} matched {bootM[mid]:.3f} "
              f"matched+outdrop {bootO[mid]:.3f} | L-3 {bootO[L-3]:.3f}", flush=True)

    # ---- refusal subspace, joint null, SPER band on the matched+outdrop vectors ----
    vv = np.zeros((L+1, d))
    for li in range(1, L+1):
        n = np.linalg.norm(vval[li]);  vv[li] = vval[li]/n if n > 1e-9 else 0
    band = list(range(int(0.65*L), int(0.90*L)+1))
    for ax in AXES:
        V = Vout[ax]
        cosv = np.array([float(V[li] @ vv[li]) for li in range(L+1)])
        Vp = np.zeros_like(V)
        for li in range(1, L+1):
            r = V[li] - cosv[li]*vv[li]; n = np.linalg.norm(r)
            if n > 1e-9: Vp[li] = r/n
        U = np.zeros((L+1, d, K_REF))
        sper = np.zeros(L+1); sperP = np.zeros(L+1)
        ci_lo = np.zeros(L+1); ci_hi = np.zeros(L+1)
        nullmean = np.zeros(L+1); nullub = np.zeros(L+1)
        for li in range(1, L+1):
            M = Dref[:, li, :]
            U[li] = topk_right(M, K_REF)
            mu = M.mean(0)
            for j in range(K_REF):
                if float(U[li][:, j] @ mu) < 0: U[li][:, j] *= -1
            sper[li] = float(np.linalg.norm(U[li].T @ V[li])**2)
            sperP[li] = float(np.linalg.norm(U[li].T @ Vp[li])**2)
            ns, ss = [], []
            for _ in range(N_NULL):
                eps = rng.choice([-1.0, 1.0], size=M.shape[0])[:, None]
                Ub = topk_right(M*eps, K_REF)
                rand = rng.standard_normal(d).astype(np.float32)
                ns.append(float(np.linalg.norm(Ub.T @ (rand/np.linalg.norm(rand)))**2))
                ss.append(float(np.linalg.norm(Ub.T @ V[li])**2))
            nullmean[li] = float(np.mean(ns)); nullub[li] = float(np.percentile(ns, 95))
            ci_lo[li] = float(np.percentile(ss, 2.5)); ci_hi[li] = float(np.percentile(ss, 97.5))
        res["axes"][ax].update(cos_valence=cosv.tolist(), sper=sper.tolist(),
                               sper_perp_val=sperP.tolist(), sper_ci_lo=ci_lo.tolist(),
                               sper_ci_hi=ci_hi.tolist(), sper_null_mean=nullmean.tolist(),
                               sper_null_p95=nullub.tolist(),
                               sper_bc=(sper-nullmean).tolist())
        res["axes"][ax]["sper_band73"] = float(np.mean([sper[l] for l in band]))
        res["axes"][ax]["null_band73"] = float(np.mean([nullub[l] for l in band]))
        print(f"  {ax}: SPER@band(0.65-0.90L) {res['axes'][ax]['sper_band73']:.4f} "
              f"vs nullUB {res['axes'][ax]['null_band73']:.4f} "
              f"| cos_val@L/2 {cosv[L//2]:+.3f}", flush=True)
    res["band_layers"] = band
    json.dump(res, open(OUT/f"analysis_{key}.json", "w"), indent=1)
    np.savez(OUT/f"Vout_{key}.npz", **{a: Vout[a] for a in AXES})
    np.savez(OUT/f"Vraw_{key}.npz", **{a: Vraw[a] for a in AXES})
    print("wrote", OUT/f"analysis_{key}.json", flush=True)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True)
    main(ap.parse_args().model)
