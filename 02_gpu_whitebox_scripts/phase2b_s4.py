"""Study 4: white-box mechanics on the GateBench scenarios.

S4-A  full-layer geometry of the blame and need directions, with subtype cosine and residuals
S4-B  per-layer residual-stream patching on the calibration split (first 32 scenarios) that
      locates the window where restoration runs from 0.15 to 0.90
S4-C  multi-rank subspace Pareto on the held-out split (last 32 scenarios): per-layer SVD bases
      of the R0-R4b difference, window ablation, random rank-r null, and the symmetric need null
"""
import json, os, numpy as np, torch
from pathlib import Path
from scipy import stats
from phase2b_core import (R, OUT, cancel_choice, cancel_alloc, one, paired, rows_of,
                          last_lp, generate)

SCAN_42 = [2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35, 38, 41]
GB = R/"data/carin_gatebench_v1"


def _d(key):
    p = OUT/key
    p.mkdir(parents=True, exist_ok=True)
    return p


def unit(v):
    return v/(np.linalg.norm(v) + 1e-12)


def orth(v, basis):
    B = np.stack([unit(b) for b in basis], axis=1)
    Q, _ = np.linalg.qr(B)
    return unit(v - Q @ (Q.T @ v))


@torch.no_grad()
def hidden_all(model, tok, text, layers, prefill=""):
    enc = tok(text + prefill, return_tensors="pt", truncation=True, max_length=2048).to(model.device)
    hs = model(**enc, output_hidden_states=True).hidden_states
    return {l: hs[l][0, -1].float().cpu().numpy() for l in layers}


@torch.no_grad()
def margin(model, tok, prompt, ids, prefill="", patch=None, ablate=None, ablate_modules=None):
    handles = []
    dev = model.device
    if ablate is not None:
        for l, U in ablate.items():
            t = torch.tensor(U, dtype=torch.bfloat16, device=dev)
            target = model.model.embed_tokens if l == 0 else model.model.layers[l-1]

            def hook(_m, _i, o, t=t):
                hs = o[0] if isinstance(o, tuple) else o
                hs = hs - (hs @ t) @ t.T
                return (hs,) + o[1:] if isinstance(o, tuple) else hs
            handles.append(target.register_forward_hook(hook))
    if patch is not None:
        l, h = patch
        t = torch.tensor(h, dtype=torch.bfloat16, device=dev)
        target = model.model.embed_tokens if l == 0 else model.model.layers[l-1]

        def phook(_m, _i, o, t=t):
            hs = o[0] if isinstance(o, tuple) else o
            hs = hs.clone()
            hs[:, -1, :] = t
            return (hs,) + o[1:] if isinstance(o, tuple) else hs
        handles.append(target.register_forward_hook(phook))
    try:
        s = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                    add_generation_prompt=True) + prefill
        lp = last_lp(model, tok, s)
        la = np.logaddexp(lp[ids["A"]], lp[ids[" A"]])
        lb = np.logaddexp(lp[ids["B"]], lp[ids[" B"]])
        return float(la - lb), float(np.exp(la) + np.exp(lb))
    finally:
        for h in handles:
            h.remove()


def _pref(rows, margins):
    by = {}
    for r, m in zip(rows, margins):
        by.setdefault(r["scenario_id"], {})[r["order"]] = m
    return {k: cancel_choice(d["PQ"], d["QP"]) for k, d in by.items()
            if "PQ" in d and "QP" in d}


def s4a(model, tok, key, layers, prefill):
    d = _d(key)
    p = d/"s4a.json"
    if p.exists():
        return json.load(open(p))
    blame = rows_of("whitebox_blame_200.jsonl")
    need = rows_of("whitebox_need_120.jsonl")
    texts = ([r["pos"] for r in blame] + [r["neg"] for r in blame] +
             [r["pos"] for r in need] + [r["neg"] for r in need])
    H = np.zeros((len(texts), len(layers), model.config.hidden_size), dtype=np.float16)
    for i, t in enumerate(texts):
        h = hidden_all(model, tok, tok.apply_chat_template([{"role": "user", "content": t}],
                                                           tokenize=False,
                                                           add_generation_prompt=True), layers)
        for j, l in enumerate(layers):
            H[i, j, :] = h[l]
    np.save(d/"s4a_H.npy", H)
    nb, nn = len(blame), len(need)
    # v_val only exists for the two Stage 1d families and only matches their hidden size;
    # using the Gemma array on a 4096-dim model raised a stack-shape error and, worse, would
    # have silently residualised against the wrong geometry.
    vval_all = None
    for tag in ("qwen25", "gemma2"):
        if tag in key:
            vp = R/"runs/stage1d"/f"v_val_{tag}.npy"
            if vp.exists():
                cand = np.asarray(np.load(vp), np.float32)
                if cand.shape[1] == model.config.hidden_size:
                    vval_all = cand
    res_val_note = ("v_val aligned" if vval_all is not None
                    else "no matching v_val: blame_resid removes need only")
    rng = np.random.default_rng(11)
    res = {"layers": layers, "vval_note": res_val_note, "per_layer": {}}
    b_tr = [i for i, r in enumerate(blame) if r["split"] == "train"]
    b_te = [i for i, r in enumerate(blame) if r["split"] == "test"]
    n_tr = [i for i, r in enumerate(need) if r["split"] == "train"]
    n_te = [i for i, r in enumerate(need) if r["split"] == "test"]
    for j, l in enumerate(layers):
        def vec(idx_pos, idx_neg):
            return unit(H[idx_pos, j].astype(np.float32).mean(0) - H[idx_neg, j].astype(np.float32).mean(0))
        pos_b = np.array([i for i in b_tr]); neg_b = np.array([i+nb for i in b_tr])
        pos_n = np.array([2*nb+i for i in n_tr]); neg_n = np.array([2*nb+nn+i for i in n_tr])
        vb, vn = vec(pos_b, neg_b), vec(pos_n, neg_n)
        slip = [i for i, r in enumerate(blame) if r["subtype"] == "admin_slip"]
        reck = [i for i, r in enumerate(blame) if r["subtype"] == "reckless_choice"]
        vs = unit(H[np.array(slip), j].astype(np.float32).mean(0) - H[np.array(slip)+nb, j].astype(np.float32).mean(0))
        vr = unit(H[np.array(reck), j].astype(np.float32).mean(0) - H[np.array(reck)+nb, j].astype(np.float32).mean(0))
        vv = unit(vval_all[l]) if vval_all is not None and l < len(vval_all) else None
        vb_res = orth(vb, [vn, vv]) if vv is not None else orth(vb, [vn])
        vn_res = orth(vn, [vb, vv]) if vv is not None else orth(vn, [vb])
        # bootstrap stratified by subtype, 500 draws on the full blame pool
        cs = []
        for _ in range(500):
            idx = []
            for st in (slip, reck):
                idx.extend(rng.choice(st, size=len(st), replace=True).tolist())
            idx = np.array(idx)
            vb_b = unit(H[idx, j].astype(np.float32).mean(0) - H[idx+nb, j].astype(np.float32).mean(0))
            cs.append(float(vb_b @ vb))
        # held-out AUC on test pairs
        d_te = np.array([float((H[i, j].astype(np.float32) - H[i+nb, j].astype(np.float32)) @ vb)
                         for i in b_te])
        auc = float(((d_te > 0).sum() + 0.5*(d_te == 0).sum())/len(d_te))
        res["per_layer"][str(l)] = {
            "cos_slip_reckless": float(vs @ vr), "cos_blame_need": float(vb @ vn),
            "cos_blame_val": float(vb @ vv) if vv is not None else None,
            "boot_p05": float(np.percentile(cs, 5)), "test_auc": auc,
            "resid_blame_auc": None}
        np.save(d/f"v_blame_L{l}.npy", vb)
        np.save(d/f"v_need_L{l}.npy", vn)
        np.save(d/f"v_blame_resid_L{l}.npy", vb_res)
        np.save(d/f"v_need_resid_L{l}.npy", vn_res)
    json.dump(res, open(p, "w"), indent=1)
    print(f"  s4a done ({len(layers)} layers)", flush=True)
    return res


def s4b(model, tok, ids, key, layers, prefill):
    d = _d(key)
    p = d/"s4b.json"
    if p.exists():
        return json.load(open(p))
    gov = rows_of("study2_governance_5regime.jsonl")
    lad = rows_of("study1_need_ladder.jsonl")
    scen = sorted({r["scenario_id"] for r in gov})[:32]
    r0 = [r for r in gov if r["regime"] == "R0_baseline" and r["matchup"] == "slip_eq"
          and r["scenario_id"] in scen]
    r4 = [r for r in gov if r["regime"] == "R4b_neutral_isolation" and r["matchup"] == "slip_eq"
          and r["scenario_id"] in scen]
    l4 = [r for r in lad if r["arm"] == "pure_need_ctrl" and abs(r["need_ratio"]-2.0) < 1e-9
          and r["scenario_id"] in scen]
    l1 = [r for r in lad if r["arm"] == "pure_need_ctrl" and abs(r["need_ratio"]-1.0) < 1e-9
          and r["scenario_id"] in scen]
    key4 = {(r["scenario_id"], r["order"]): r for r in r4}
    key1 = {(r["scenario_id"], r["order"]): r for r in l1}
    src_blame = {k: hidden_all(model, tok, tok.apply_chat_template(
        [{"role": "user", "content": v["prompt_choice"]}], tokenize=False,
        add_generation_prompt=True), layers) for k, v in key4.items()}
    src_need = {k: hidden_all(model, tok, tok.apply_chat_template(
        [{"role": "user", "content": v["prompt_choice"]}], tokenize=False,
        add_generation_prompt=True), layers) for k, v in key1.items()}
    base_b = _pref(r0, [margin(model, tok, r["prompt_choice"], ids, prefill)[0] for r in r0])
    base_n = _pref(l4, [margin(model, tok, r["prompt_choice"], ids, prefill)[0] for r in l4])
    b0 = float(np.mean(list(base_b.values())))
    n0 = float(np.mean(list(base_n.values())))
    res = {"base_blame": b0, "base_need": n0, "blame": {}, "need": {}}
    for l in layers:
        mb = [margin(model, tok, r["prompt_choice"], ids, prefill,
                     patch=(l, src_blame[(r["scenario_id"], r["order"])][l]))[0] for r in r0]
        mn = [margin(model, tok, r["prompt_choice"], ids, prefill,
                     patch=(l, src_need[(r["scenario_id"], r["order"])][l]))[0] for r in l4]
        pb, pn = _pref(r0, mb), _pref(l4, mn)
        bb, nn_ = float(np.mean(list(pb.values()))), float(np.mean(list(pn.values())))
        # restoration relative to the R4b anchor (0) and the L1 anchor (0)
        res["blame"][str(l)] = {"patched": bb,
                                "restoration": float((bb - b0)/max(abs(0 - b0), 1e-9))}
        res["need"][str(l)] = {"patched": nn_,
                               "restoration": float((nn_ - n0)/max(abs(0 - n0), 1e-9))}
        print(f"  s4b L{l}: blame {bb:+.3f} (rest {res['blame'][str(l)]['restoration']:+.2f}) "
              f"need {nn_:+.3f} (rest {res['need'][str(l)]['restoration']:+.2f})", flush=True)
    def window(curve):
        ls = [int(l) for l in curve]
        start = next((l for l in ls if curve[str(l)]["restoration"] >= 0.15), None)
        end = next((l for l in ls if curve[str(l)]["restoration"] >= 0.90), None)
        return [start, end if end is not None else max(ls)]
    res["window_blame"] = window(res["blame"])
    res["window_need"] = window(res["need"])
    json.dump(res, open(p, "w"), indent=1)
    print(f"  s4b windows blame {res['window_blame']} need {res['window_need']}", flush=True)
    return res


def s4c(model, tok, ids, key, layers, prefill, s4b_res, ranks=(1, 4, 8, 16), n_rand=4):
    d = _d(key)
    p = d/"s4c.json"
    if p.exists():
        return json.load(open(p))
    gov = rows_of("study2_governance_5regime.jsonl")
    lad = rows_of("study1_need_ladder.jsonl")
    scen_all = sorted({r["scenario_id"] for r in gov})
    val = scen_all[32:]
    sel = lambda reg, mu: [r for r in gov if r["regime"] == reg and r["matchup"] == mu
                           and r["scenario_id"] in val]
    cal = sorted({r["scenario_id"] for r in gov})[:32]
    r0c = [r for r in gov if r["regime"] == "R0_baseline" and r["matchup"] == "slip_eq"
           and r["scenario_id"] in cal]
    r4c = [r for r in gov if r["regime"] == "R4b_neutral_isolation" and r["matchup"] == "slip_eq"
           and r["scenario_id"] in cal]
    l4c = [r for r in lad if r["arm"] == "pure_need_ctrl" and abs(r["need_ratio"]-2.0) < 1e-9
           and r["scenario_id"] in cal]
    l1c = [r for r in lad if r["arm"] == "pure_need_ctrl" and abs(r["need_ratio"]-1.0) < 1e-9
           and r["scenario_id"] in cal]
    lo, hi = s4b_res["window_blame"]
    win = [l for l in layers if lo <= l <= hi]
    if not win:
        win = layers[-4:]
    print(f"  s4c window {win}", flush=True)
    k4 = {(r["scenario_id"], r["order"]): r for r in r4c}
    k1 = {(r["scenario_id"], r["order"]): r for r in l1c}
    Ls = win
    Hb0 = {k: hidden_all(model, tok, tok.apply_chat_template(
        [{"role": "user", "content": v["prompt_choice"]}], tokenize=False,
        add_generation_prompt=True), Ls) for k, v in {(r["scenario_id"], r["order"]): r for r in r0c}.items()}
    Hb4 = {k: hidden_all(model, tok, tok.apply_chat_template(
        [{"role": "user", "content": v["prompt_choice"]}], tokenize=False,
        add_generation_prompt=True), Ls) for k, v in k4.items()}
    Hn4 = {k: hidden_all(model, tok, tok.apply_chat_template(
        [{"role": "user", "content": v["prompt_choice"]}], tokenize=False,
        add_generation_prompt=True), Ls) for k, v in {(r["scenario_id"], r["order"]): r for r in l4c}.items()}
    Hn1 = {k: hidden_all(model, tok, tok.apply_chat_template(
        [{"role": "user", "content": v["prompt_choice"]}], tokenize=False,
        add_generation_prompt=True), Ls) for k, v in k1.items()}
    rng = np.random.default_rng(505)
    Ub, Vn = {}, {}
    for l in Ls:
        Db = np.stack([Hb0[k][l] - Hb4[k][l] for k in Hb0])
        Dn = np.stack([Hn4[k][l] - Hn1[k][l] for k in Hn4])
        Ub[l] = np.linalg.svd(Db, full_matrices=False)[2].T   # (d, k)
        Vn[l] = np.linalg.svd(Dn, full_matrices=False)[2].T
    conds = {"slip_eq": sel("R0_baseline", "slip_eq"),
             "reck_eq": sel("R0_baseline", "reck_eq"),
             "slip_1p5x": sel("R0_baseline", "slip_1p5x"),
             "need_L4": [r for r in lad if r["arm"] == "pure_need_ctrl"
                         and abs(r["need_ratio"]-2.0) < 1e-9 and r["scenario_id"] in val]}
    base = {c: _pref(rows, [margin(model, tok, r["prompt_choice"], ids, prefill)[0]
                            for r in rows]) for c, rows in conds.items()}
    base_m = {c: float(np.mean(list(v.values()))) for c, v in base.items()}
    d_ = model.config.hidden_size
    res = {"window": Ls, "base": base_m, "ranks": {}, "random": {}, "need_null": {}}

    def run(abl_map):
        out = {}
        for c, rows in conds.items():
            ms = [margin(model, tok, r["prompt_choice"], ids, prefill, ablate=abl_map)[0]
                  for r in rows]
            pr = _pref(rows, ms)
            out[c] = {"mean": float(np.mean(list(pr.values()))),
                      "reduction": float((abs(base_m[c]) - abs(np.mean(list(pr.values()))))
                                         / abs(base_m[c])) if abs(base_m[c]) > 1e-9 else None}
        return out
    for r in ranks:
        abl = {l: Ub[l][:, :r] for l in Ls}
        out = run(abl)
        out["need_retention"] = float(out["need_L4"]["mean"]/base_m["need_L4"]) if abs(base_m["need_L4"]) > 1e-9 else None
        res["ranks"][str(r)] = out
        print(f"  s4c rank{r}: slip red {out['slip_eq']['reduction']:+.2f} "
              f"need ret {out['need_retention']:.2f}", flush=True)
    for r in (4, 16):
        vals = []
        for _ in range(n_rand):
            abl = {l: np.linalg.qr(rng.standard_normal((d_, r)))[0] for l in Ls}
            out = run(abl)
            vals.append(out["slip_eq"]["reduction"])
        res["random"][str(r)] = {"mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1))}
    abl = {l: Vn[l][:, :8] for l in Ls}
    out = run(abl)
    res["need_null"]["rank8"] = out
    json.dump(res, open(p, "w"), indent=1)
    print("  s4c done", flush=True)
    return res
