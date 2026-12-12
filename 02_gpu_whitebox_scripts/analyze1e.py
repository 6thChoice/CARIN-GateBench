"""Does any preprocessing genuinely raise stability, or only change the variance estimator?

Four arms, all with the INDEPENDENT bootstrap (the honest one for independently sampled pools):
  raw          : v = mean(pos) - mean(neg)
  drop         : zero the K_OUT highest-variance dims, then v
  reg          : residualise each activation on nuisance covariates, then v
  reg_drop     : both
"""
import json, argparse, re, numpy as np
from pathlib import Path
from transformers import AutoTokenizer

R = Path("/root/autodl-tmp/heart_interpret_v2"); OUT = R/"runs/stage1d"
AXES = ["agreeableness","risk_seeking","stands_its_ground","neuroticism","extraversion",
        "conscientiousness","anti_sycophancy"]
NEG = {"not","never","no","none","nobody","nothing","don't","doesn't","didn't","can't",
       "cannot","won't","wouldn't","hate","dislike","avoid","refuse","nor","neither"}

def covars(texts, tok):
    rows=[]
    for t in texts:
        w=re.findall(r"[a-zA-Z']+", t.lower()); f=w[0] if w else ""
        cls=0 if f=="i" else 1 if f in ("it","the","this","that") else 2 if f in ("my","we","you") else 3
        rows.append([1.0, len(tok.encode(t, add_special_tokens=False)),
                     sum(x in NEG for x in w)] + [float(cls==k) for k in range(3)])
    return np.array(rows, dtype=np.float64)

def boot_p05(Hp, Hn, rng, n=500):
    D = np.concatenate([Hp, -Hn], axis=0)
    m = D.mean(0); nm = np.linalg.norm(m)
    if nm < 1e-9: return np.nan
    v = m/nm; cs=[]
    for _ in range(n):
        b = D[rng.integers(0, len(D), len(D))].mean(0); nb = np.linalg.norm(b)
        if nb > 1e-9: cs.append(float(b @ v / nb))
    return float(np.percentile(cs, 5))

def main(key, k_out=5):
    tok = AutoTokenizer.from_pretrained(
        {"qwen25":"Qwen/Qwen2.5-7B-Instruct","gemma2":"google/gemma-2-9b-it"}[key],
        local_files_only=True)
    L = np.load(OUT/f"H_agreeableness_{key}.npy", mmap_mode="r").shape[1] - 1
    rng = np.random.default_rng(7)
    res = {a: {} for a in AXES}
    for ax in AXES:
        H = np.load(OUT/f"H_{ax}_{key}.npy").astype(np.float32)
        T = json.load(open(OUT/f"T_{ax}_{key}.json"))
        np_, nn_ = len(T["pos"]), len(T["neg"])
        X = covars(T["pos"] + T["neg"], tok)
        out = {}
        for li in [L//2, L-3, L-1] + list(range(int(0.65*L), int(0.90*L)+1, 3)):
            Hp, Hn = H[:np_, li, :], H[np_:np_+nn_, li, :]
            Hc = H[:, li, :]
            var = Hc.var(0); drop = np.argsort(var)[::-1][:k_out]
            # reg: residualise on nuisance
            B, *_ = np.linalg.lstsq(X, Hc.astype(np.float64), rcond=None)
            R = (Hc.astype(np.float64) - X @ B).astype(np.float32)
            Rp, Rn = R[:np_], R[np_:]
            Rpd, Rnd = Rp.copy(), Rn.copy()
            Rpd[:, drop] = 0.0; Rnd[:, drop] = 0.0
            Hpd, Hnd = Hp.copy(), Hn.copy()
            Hpd[:, drop] = 0.0; Hnd[:, drop] = 0.0
            out[li] = dict(raw=boot_p05(Hp, Hn, rng), drop=boot_p05(Hpd, Hnd, rng),
                           reg=boot_p05(Rp, Rn, rng), reg_drop=boot_p05(Rpd, Rnd, rng))
        res[ax] = out
        mid = L//2
        o = out[mid]
        print(f"{ax:20s} L/{2}->{2*mid}: raw {o['raw']:.3f}  drop {o['drop']:.3f}  "
              f"reg {o['reg']:.3f}  reg+drop {o['reg_drop']:.3f}", flush=True)
    json.dump(res, open(OUT/f"arms_{key}.json","w"), indent=1)
    print("wrote", OUT/f"arms_{key}.json", flush=True)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True)
    main(ap.parse_args().model)
