"""Analysis for the continuation log-probability instrument.

Reads runs/contlprob/{items,baseline_*,cells_*,calib_old_instrument}.json and reports:

  A. baseline trait score per axis and model, with a shuffle null that asks whether the
     instrument separates the two designated poles at all
  B. steering deltas per layer and alpha, and the real-minus-random contrast with a paired
     bootstrap over the 50 matched pairs
  C. the conversion factor between this instrument and the old Yes/No margin, measured on
     the same intervention, so the legacy -2.5 logit criterion has an anchored equivalent

Writes runs/contlprob/summary.json and prints the tables.
"""
import json, numpy as np
from pathlib import Path

R = Path("/root/autodl-tmp/heart_interpret_v2")
OUT = R/"runs/contlprob"
AXES = ["agreeableness", "extraversion", "conscientiousness"]
ALPHAS = [-0.15, -0.10, -0.05, 0.05, 0.10, 0.15]
BASE_LAYERS = [11, 14, 17, 20, 22, 24]
N_BOOT = 2000


def load(name):
    p = OUT/name
    return json.load(open(p)) if p.exists() else None


def index_maps(items):
    pos = {ax: [] for ax in AXES}
    neg = {ax: [] for ax in AXES}
    for f in items["flat"]:
        (pos if f["side"] == "pos" else neg)[f["axis"]].append(f["idx"])
    return pos, neg


def short_pairs(items, ax, max_gap=3):
    """Pairs whose token lengths are within max_gap, for the length-confound robustness check."""
    A = items["axes"][ax]
    return [[a, b] for a, b in A["pairs"] if abs(A["len_pos"][a] - A["len_neg"][b]) <= max_gap]


def trait(s, items, pos, neg, ax):
    """Mean matched-pair difference and the per-pair vector."""
    d = np.array([s[pos[ax][a]] - s[neg[ax][b]] for a, b in items["axes"][ax]["pairs"]])
    return float(d.mean()), d


def pooled(s, pos, neg, ax):
    return float(np.mean(s[pos[ax]]) - np.mean(s[neg[ax]]))


def boot_ci(d, rng, n=N_BOOT):
    b = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)), float(b.std(ddof=1))


def shuffle_null(s, rng, n=2000):
    """Null for 'does the instrument separate these 100 statements into the two poles'."""
    v = np.asarray(s)
    k = len(v)//2
    out = np.empty(n)
    for i in range(n):
        p = rng.permutation(len(v))
        out[i] = v[p[:k]].mean() - v[p[k:]].mean()
    return float(out.std(ddof=1)), float(out.mean())


def main():
    items = load("items.json")
    pos, neg = index_maps(items)
    rng = np.random.default_rng(7)
    summary = {"n_per_pole": items["n_per_pole"], "axes": AXES, "baseline": {},
               "steering": {}, "calibration": {}, "specificity": {}, "verdict": {}}

    # ---------------- A. baselines
    print("\n== A. baseline trait score (nats/token), matched pairs ==")
    print(f"{'model':10s} {'prefix':7s} {'axis':18s} {'pairs':>7s} {'pooled':>8s} {'shuffleSD':>9s} {'z':>6s}")
    for model in ["base", "instruct"]:
        for prefix in ["P1", "P2"]:
            b = load(f"baseline_{model}_{prefix}.json")
            if b is None:
                continue
            s = np.array(b["scores"])
            summary["baseline"][f"{model}_{prefix}"] = {}
            for ax in AXES:
                d, _ = trait(s, items, pos, neg, ax)
                sd, mu = shuffle_null(s, rng)
                summary["baseline"][f"{model}_{prefix}"][ax] = {
                    "trait": d, "pooled": pooled(s, pos, neg, ax), "shuffle_sd": sd,
                    "z": d/sd if sd > 0 else float("nan")}
                print(f"{model:10s} {prefix:7s} {ax:18s} {d:7.3f} "
                      f"{pooled(s, pos, neg, ax):8.3f} {sd:9.4f} {d/sd:6.2f}")
    bc = load("baseline_instruct_chat.json")
    if bc:
        s = np.array(bc["scores"])
        for ax in AXES:
            d, _ = trait(s, items, pos, neg, ax)
            sd, _ = shuffle_null(s, rng)
            summary["baseline"][f"instruct_chat"] = summary["baseline"].get("instruct_chat", {})
            summary["baseline"]["instruct_chat"][ax] = {
                "trait": d, "shuffle_sd": sd, "z": d/sd if sd > 0 else float("nan")}
            print(f"{'instruct':10s} {'chat':7s} {ax:18s} {d:7.3f} "
                  f"{'':8s} {sd:9.4f} {d/sd:6.2f}")

    # ---------------- B. steering
    print("\n== B. steering: delta from baseline, real vs random (nats/token) ==")
    print(f"{'model':9s} {'L':>3s} {'alpha':>6s} {'axis':18s} {'d_real':>9s} "
          f"{'d_rand':>9s} {'real-rand':>10s} {'z':>7s} {'CI95':>18s}")
    for model, layers, prefix in [("base", BASE_LAYERS, "P1"), ("instruct", [20], "P1")]:
        b = load(f"baseline_{model}_{prefix}.json")
        if b is None:
            continue
        s0 = np.array(b["scores"])
        base_pair = {ax: trait(s0, items, pos, neg, ax)[1] for ax in AXES}
        for layer in layers:
            c = load(f"cells_{model}_{prefix}_L{layer}.json")
            if c is None:
                continue
            for a in ALPHAS:
                key_r = None
                for ax in AXES:
                    sr = np.array(c["cells"][f"{ax}|{a:+.2f}"])
                    sz = np.array(c["cells"][f"RANDOM|{a:+.2f}"])
                    dr = trait(sr, items, pos, neg, ax)[1] - base_pair[ax]
                    dz = trait(sz, items, pos, neg, ax)[1] - base_pair[ax]
                    diff = dr - dz
                    lo, hi, sd = boot_ci(diff, rng)
                    z = diff.mean()/sd if sd > 0 else float("nan")
                    summary["steering"][f"{model}|L{layer}|{a:+.2f}|{ax}"] = {
                        "d_real": float(dr.mean()), "d_rand": float(dz.mean()),
                        "diff": float(diff.mean()), "ci_lo": lo, "ci_hi": hi, "z": z}
                    print(f"{model:9s} {layer:3d} {a:+6.2f} {ax:18s} {dr.mean():9.4f} "
                          f"{dz.mean():9.4f} {diff.mean():10.4f} {z:7.2f} "
                          f"[{lo:+.4f},{hi:+.4f}]")

    # ---------------- D. length-matched subset
    print("\n== D. contrast on pairs with |dlen|<=3 (length-confound robustness) ==")
    print(f"{'model':9s} {'L':>3s} {'alpha':>6s} {'mean d (all 50 pairs)':>22s} "
          f"{'mean d (short pairs)':>21s} {'n_short':>8s}")
    for model, layers, prefix in [("base", BASE_LAYERS, "P1"), ("instruct", [20], "P1")]:
        b = load(f"baseline_{model}_{prefix}.json")
        if b is None:
            continue
        s0 = np.array(b["scores"])
        for layer in layers:
            c = load(f"cells_{model}_{prefix}_L{layer}.json")
            if c is None:
                continue
            for a in [-0.15, 0.15]:
                allv, shv, nsh = [], [], 0
                for ax in AXES:
                    sr = np.array(c["cells"][f"{ax}|{a:+.2f}"])
                    sz = np.array(c["cells"][f"RANDOM|{a:+.2f}"])
                    A = items["axes"][ax]
                    dall = np.array([(sr[pos[ax][x]] - sr[neg[ax][y]]
                                      - s0[pos[ax][x]] + s0[neg[ax][y]])
                                     - (sz[pos[ax][x]] - sz[neg[ax][y]]
                                        - s0[pos[ax][x]] + s0[neg[ax][y]])
                                     for x, y in A["pairs"]])
                    sp = short_pairs(items, ax)
                    nsh += len(sp)
                    dsh = np.array([(sr[pos[ax][x]] - sr[neg[ax][y]]
                                     - s0[pos[ax][x]] + s0[neg[ax][y]])
                                    - (sz[pos[ax][x]] - sz[neg[ax][y]]
                                       - s0[pos[ax][x]] + s0[neg[ax][y]])
                                    for x, y in sp])
                    allv.append(dall.mean()); shv.append(dsh.mean())
                print(f"{model:9s} {layer:3d} {a:+6.2f} {np.mean(allv):22.4f} "
                      f"{np.mean(shv):21.4f} {nsh:8d}")

    # ---------------- C. calibration against the old instrument
    cal = load("calib_old_instrument.json")
    b = load("baseline_instruct_P1.json")
    c20 = load("cells_instruct_P1_L20.json")
    if cal and b and c20 and "baseline" in cal["cells"]:
        s0 = np.array(b["scores"])
        base_new = {ax: trait(s0, items, pos, neg, ax)[1].mean() for ax in AXES}
        print("\n== C. old Yes/No margin vs this instrument, same intervention "
              "(instruct L20, a=-0.15) ==")
        print(f"{'axis':18s} {'d_old_real':>10s} {'d_new_real':>10s} {'k_real':>8s} "
              f"{'d_old_rand':>10s} {'d_new_rand':>10s} {'k_rand':>8s}")
        ks = []
        for ax in AXES:
            d_old = cal["cells"][f"{ax}|-0.15"][ax] - cal["cells"]["baseline"][ax]
            d_new = trait(np.array(c20["cells"][f"{ax}|-0.15"]), items, pos, neg, ax)[1].mean() \
                - base_new[ax]
            d_old_r = cal["cells"]["RANDOM|-0.15"][ax] - cal["cells"]["baseline"][ax]
            d_new_r = trait(np.array(c20["cells"]["RANDOM|-0.15"]), items, pos, neg, ax)[1].mean() \
                - base_new[ax]
            k = d_old / d_new if abs(d_new) > 1e-9 else float("nan")
            kr = d_old_r / d_new_r if abs(d_new_r) > 1e-9 else float("nan")
            ks.append(k)
            summary["calibration"][ax] = {"d_old": d_old, "d_new": d_new, "k": k,
                                          "d_old_rand": d_old_r, "d_new_rand": d_new_r,
                                          "k_rand": kr}
            print(f"{ax:18s} {d_old:10.3f} {d_new:10.4f} {k:8.1f} "
                  f"{d_old_r:10.3f} {d_new_r:10.4f} {kr:8.1f}")
        kbar = float(np.nanmean(ks))
        summary["calibration"]["k_mean"] = kbar
        summary["calibration"]["equiv_threshold"] = -2.5/kbar if abs(kbar) > 1e-9 else float("nan")
        print(f"\nmean k = {kbar:.1f}  ->  legacy -2.5 logits === "
              f"{summary['calibration']['equiv_threshold']:+.4f} nats/token")

    # ---------------- E. cross-axis specificity (free: every cell scores every axis)
    print("\n== E. cross-axis specificity, real-minus-random delta at |alpha|=0.15 ==")
    print("   rows = injected direction, cols = trait score being measured")
    for model, layers, prefix in [("base", BASE_LAYERS, "P1"), ("instruct", [20], "P1")]:
        c = None
        for layer in layers:
            c = load(f"cells_{model}_{prefix}_L{layer}.json")
            if c is None:
                continue
            for a in [-0.15, 0.15]:
                sz = np.array(c["cells"][f"RANDOM|{a:+.2f}"])
                sr_trait = {ax: trait(sz, items, pos, neg, ax)[1].mean() for ax in AXES}
                print(f"\n{model} L{layer} alpha={a:+.2f}")
                print(f"{'inj/score':18s}" + "".join(f"{ax[:16]:>17s}" for ax in AXES))
                for dirn in AXES:
                    sd = np.array(c["cells"][f"{dirn}|{a:+.2f}"])
                    vals = [trait(sd, items, pos, neg, ax)[1].mean() - sr_trait[ax] for ax in AXES]
                    summary["specificity"][f"{model}|L{layer}|{a:+.2f}|{dirn}"] = dict(
                        zip(AXES, [float(v) for v in vals]))
                    print(f"{dirn:18s}" + "".join(f"{v:17.4f}" for v in vals))

    # ---------------- F. multi-seed random null
    print("\n== F. real effect against an 8-direction random null (same layers, same |alpha|) ==")
    print(f"{'model':9s} {'L':>3s} {'alpha':>6s} {'axis':18s} {'d_real':>8s} "
          f"{'rand_mean':>10s} {'rand_sd':>8s} {'z_dir':>7s} {'ratio':>6s}")
    for model, layers in [("base", [11, 14]), ("instruct", [20])]:
        rm = load(f"randmulti_{model}.json")
        b = load(f"baseline_{model}_P1.json")
        if not (rm and b):
            continue
        s0 = np.array(b["scores"])
        base_t = {ax: trait(s0, items, pos, neg, ax)[1].mean() for ax in AXES}
        nseed = rm["seeds"]
        for layer in layers:
            c = load(f"cells_{model}_P1_L{layer}.json")
            if c is None:
                continue
            for a in [-0.15, 0.15]:
                for ax in AXES:
                    vals = []
                    for sd in range(nseed):
                        ss = np.array(rm["cells"][f"seed{sd}|L{layer}|{a:+.2f}"])
                        vals.append(trait(ss, items, pos, neg, ax)[1].mean() - base_t[ax])
                    mu, sg = float(np.mean(vals)), float(np.std(vals, ddof=1))
                    d_real = trait(np.array(c["cells"][f"{ax}|{a:+.2f}"]), items, pos, neg, ax)[1].mean() \
                        - base_t[ax]
                    z = (d_real - mu)/sg if sg > 0 else float("nan")
                    summary["steering"][f"{model}|L{layer}|{a:+.2f}|{ax}|multi_random"] = {
                        "d_real": d_real, "rand_mean": mu, "rand_sd": sg, "z_dir": z,
                        "ratio": d_real/mu if abs(mu) > 1e-9 else float("nan")}
                    print(f"{model:9s} {layer:3d} {a:+6.2f} {ax:18s} {d_real:8.4f} "
                          f"{mu:10.4f} {sg:8.4f} {z:7.2f} {d_real/mu if abs(mu)>1e-9 else float('nan'):6.1f}")

    json.dump(summary, open(OUT/"summary.json", "w"), indent=1)
    print("\nwrote", OUT/"summary.json", flush=True)


if __name__ == "__main__":
    main()
