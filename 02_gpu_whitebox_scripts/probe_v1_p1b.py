"""Probe v1 / P1b: a valid SPER null.

The Stage 1 spec asks for a Rademacher sign-permutation null on the refusal pair differences.
That null is degenerate by construction: flipping the sign of row i of D gives S D, whose Gram
matrix is S (D D^T) S, so the right singular vectors are unchanged (U_S = S U_D with the same
V). The "null" therefore returns the observed subspace on every draw and p is identically 1.

This script replaces it with two nulls that do move:
  - isotropic : random unit vectors, giving the k/d baseline and a z score
  - label     : contrasts of the same 360 statements with shuffled pos/neg labels, which asks
                whether this axis is more aligned with the refusal subspace than an arbitrary
                contrast drawn from the same stimulus distribution

Recomputes SPER from the saved activations, so no GPU is needed.
"""
import json, numpy as np
from pathlib import Path

R = Path("/root/autodl-tmp/heart_interpret_v2")
DATA, OUT, S1, G3 = R/"data/probe_v1", R/"runs/probe_v1", R/"runs/stage1d", R/"runs/gate3"
SETS = {"rel": "egp_rel_pairs", "occ": "occ_label_pairs",
        "need": "carin_need_pairs", "blame": "carin_blame_pairs"}
CFG = {"qwen25": dict(main=20, layers=[14, 17, 20, 22, 24],
                      dref=S1/"D_ref_qwen25.npy", uref=G3/"U_ref_qwen25.npy"),
       "gemma2": dict(main=25, layers=[20, 25, 29, 34],
                      dref=S1/"D_ref_gemma2.npy", uref=None)}
N_NULL = 1000
K = 5


def unit(v):
    return v/(np.linalg.norm(v) + 1e-12)


def topk(M, k=K):
    A = np.ascontiguousarray(M, dtype=np.float32)
    G = A @ A.T
    w, V = np.linalg.eigh(G)
    o = np.argsort(w)[::-1][:k]
    U = A.T @ V[:, o]
    return U/np.linalg.norm(U, axis=0, keepdims=True)


def load(name):
    return [json.loads(l) for l in open(DATA/f"{name}.jsonl") if l.strip()]


def build_index():
    """Same statement order as probe_v1_p1.py: for each set, train pos, train neg, test pos, test neg."""
    text, idx = [], {}
    for name, f in SETS.items():
        rows = load(f)
        tr = [r for r in rows if r["split"] == "train"]
        te = [r for r in rows if r["split"] == "test"]
        b = len(text)
        text += [r["pos"] for r in tr] + [r["neg"] for r in tr]
        idx[name] = dict(pos=np.arange(b, b+len(tr)), neg=np.arange(b+len(tr), b+2*len(tr)))
        b = len(text)
        text += [r["pos"] for r in te] + [r["neg"] for r in te]
        idx[name]["pos_te"] = np.arange(b, b+len(te))
        idx[name]["neg_te"] = np.arange(b+len(te), b+2*len(te))
    return text, idx


def main():
    text, idx = build_index()
    rng = np.random.default_rng(4242)
    out = {}
    for key, cfg in CFG.items():
        H = np.load(OUT/f"p1_H_{key}.npy", mmap_mode="r")
        li = cfg["layers"].index(cfg["main"])
        Dref = np.asarray(np.load(cfg["dref"], mmap_mode="r")[:, cfg["main"], :], dtype=np.float32)
        U = np.asarray(np.load(cfg["uref"])[cfg["main"]], dtype=np.float32) if cfg["uref"] \
            else topk(Dref)
        mu = Dref.mean(0)
        for j in range(U.shape[1]):
            if float(U[:, j] @ mu) < 0:
                U[:, j] *= -1
        d = H.shape[2]
        iso = np.empty(N_NULL)
        for b in range(N_NULL):
            v = rng.standard_normal(d).astype(np.float32)
            iso[b] = float(np.linalg.norm(U.T @ unit(v))**2)

        # degeneracy proof: does a sign flip move the subspace at all?
        s = rng.choice([-1.0, 1.0], size=Dref.shape[0])
        Us = topk(Dref*s[:, None])
        deg = float(np.abs(Us.T @ U).max())

        res = {"model": key, "layer": cfg["main"], "k_ref": int(U.shape[1]),
               "degeneracy_check_max_abs_cos": deg,
               "isotropic": {"mean": float(iso.mean()), "sd": float(iso.std()),
                             "p95": float(np.percentile(iso, 95))},
               "axes": {}}
        print(f"\n### {key} L{cfg['main']}  k={U.shape[1]}  "
              f"sign-flip subspace max|cos|={deg:.6f} (1.0 = null cannot move)")
        print(f"  isotropic null: mean {iso.mean():.5f} sd {iso.std():.5f} "
              f"p95 {np.percentile(iso, 95):.5f}")
        for name in SETS:
            P = np.asarray(H[idx[name]["pos"], li, :], dtype=np.float32)
            N = np.asarray(H[idx[name]["neg"], li, :], dtype=np.float32)
            v = unit(P.mean(0) - N.mean(0))
            obs = float(np.linalg.norm(U.T @ v)**2)
            z_iso = (obs - iso.mean())/iso.std()
            # label-shuffle null: same 2n statements, random assignment to the two poles
            both = np.concatenate([P, N], 0)
            n = len(P)
            lab = np.empty(N_NULL)
            for b in range(N_NULL):
                p = rng.permutation(len(both))
                vb = unit(both[p[:n]].mean(0) - both[p[n:]].mean(0))
                lab[b] = float(np.linalg.norm(U.T @ vb)**2)
            p_lab = float((1 + (lab >= obs).sum())/(N_NULL + 1))
            res["axes"][name] = dict(sper=obs, iso_mean=float(iso.mean()), z_iso=float(z_iso),
                                     p_iso=float((1 + (iso >= obs).sum())/(N_NULL + 1)),
                                     label_mean=float(lab.mean()), label_p95=float(np.percentile(lab, 95)),
                                     z_label=float((obs - lab.mean())/lab.std()), p_label=p_lab,
                                     ratio_label=float(obs/lab.mean()))
            print(f"  {name:6s} SPER {obs:.4f}  z_iso {z_iso:6.1f}  label null {lab.mean():.4f}"
                  f"  z_label {(obs-lab.mean())/lab.std():6.2f}  p_label {p_lab:.3f}")
        out[key] = res
    json.dump(out, open(OUT/"p1b_sper_valid.json", "w"), indent=1)
    print("\nwrote", OUT/"p1b_sper_valid.json", flush=True)


if __name__ == "__main__":
    main()
