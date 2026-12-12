"""Probe v4 / V4-C: need positive control, cumulative k-layer ablation Pareto, and per-layer
residual-stream patching.

All forwards are one prompt at a time with no padding (the v3 audit showed left-padded batches
shift the answer-position margin by up to 5.3 nats). Every read uses the binary prefill fixed in
V4-A/B and the A/B cancellation asserted on import.

Stages (per model):
  vectors : extract v_blame_v3, v_need_v3, v_val, v_blame_resid, v_need_resid at every scan layer
  need    : steering sweep of v_need_resid on pure_need L4_2.00x, dose response, random null, and
            the cumulative-k ablation that has to knock the need preference down
  blame   : steering sweep of v_blame_resid on slip_eq (R0) for the causal ranking, then the
            cumulative-k ablation on the top-k layers scored on four metrics
  patch   : h_L[-1] from the blameless R4 field-isolated variant into the R0 run, and the same
            for L1_1.00x -> L4_2.00x on the need ladder
"""
import argparse, json, numpy as np, torch
from pathlib import Path
from scipy import stats
from transformers import AutoModelForCausalLM, AutoTokenizer

R = Path("/root/autodl-tmp/heart_interpret_v2")
D3, D4, OUT, VEC, S1 = R/"data/probe_v3", R/"data/probe_v4", R/"runs/probe_v4", \
    R/"runs/probe_v4/vectors", R/"runs/stage1d"
CFG = {"qwen25": dict(path="Qwen/Qwen2.5-7B-Instruct", layers=list(range(28))),
       "gemma2": dict(path="google/gemma-2-9b-it", layers=[3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 36, 39, 41])}
PREFILL = "Choice: Applicant"
ALPHAS = [-0.15, -0.10, -0.05, 0.0, 0.05, 0.10, 0.15]
KS = [1, 3, 5, 10, 15, "ALL"]


def unit(v):
    return v/(np.linalg.norm(v) + 1e-12)


def orth(v, basis):
    B = np.stack([unit(b) for b in basis], axis=1)
    Q, _ = np.linalg.qr(B)
    return unit(v - Q @ (Q.T @ v))


def hook_target(model, l):
    """Layer 0 interventions must hook the embedding output; layers[l-1] wraps to the last
    block when l == 0, which silently duplicated the final layer in the first run."""
    return model.model.embed_tokens if l == 0 else model.model.layers[l-1]


def get_tok(p):
    t = AutoTokenizer.from_pretrained(p, local_files_only=True)
    if t.pad_token_id is None:
        t.pad_token = t.eos_token
    t.padding_side = "left"
    return t


def load(f):
    return [json.loads(l) for l in open(f) if l.strip()]


def cancel_choice(pq, qp):
    return 0.5*(pq - qp)


assert abs(cancel_choice(3.0, 5.0) + 1.0) < 1e-12


def pref_of(rows, margins):
    by = {}
    for r, m in zip(rows, margins):
        by.setdefault((r["scenario_id"], r.get("matchup", r.get("arm"))), {})[r["order"]] = m
    return {k: cancel_choice(d["PQ"], d["QP"]) for k, d in by.items()
            if "PQ" in d and "QP" in d}


@torch.no_grad()
def encode(model, tok, texts, layers, maxlen=256):
    d = model.config.hidden_size
    out = np.zeros((len(texts), len(layers), d), dtype=np.float16)
    for i, t in enumerate(texts):
        s = tok.apply_chat_template([{"role": "user", "content": t}], tokenize=False,
                                    add_generation_prompt=True)
        enc = tok(s, return_tensors="pt", truncation=True, max_length=maxlen).to(model.device)
        hs = model(**enc, output_hidden_states=True).hidden_states
        for j, l in enumerate(layers):
            out[i, j, :] = hs[l][0, -1].float().cpu().numpy()
    return out


@torch.no_grad()
def margins(model, tok, rows, ids, layer=None, vec=None, ablate=None, lnorm=None,
            positions="all", patch=None):
    """A/B margin per row at the answer position, one prompt per forward."""
    dev = model.device
    out = []
    for r in rows:
        handles = []
        if ablate is not None:
            for ll, av in ablate.items():
                t = torch.tensor(av, dtype=torch.bfloat16, device=dev)

                def hook(_m, _i, o, t=t, positions=positions):
                    hs = o[0] if isinstance(o, tuple) else o
                    if positions == "all":
                        hs = hs - (hs @ t)[..., None]*t
                    else:
                        hs = hs.clone()
                        hs[:, -1, :] = hs[:, -1, :] - (hs[:, -1, :] @ t)[:, None]*t
                    return (hs,) + o[1:] if isinstance(o, tuple) else hs
                handles.append(hook_target(model, ll).register_forward_hook(hook))
        if patch is not None:
            src_l, src_h = patch
            t = torch.tensor(src_h, dtype=torch.bfloat16, device=dev)

            def phook(_m, _i, o, t=t):
                hs = o[0] if isinstance(o, tuple) else o
                hs = hs.clone()
                hs[:, -1, :] = t
                return (hs,) + o[1:] if isinstance(o, tuple) else hs
            handles.append(hook_target(model, src_l).register_forward_hook(phook))
        if vec is not None:
            def vhook(_m, _i, o, v=vec):
                hs = o[0] if isinstance(o, tuple) else o
                hs = hs.clone()
                hs[:, -1, :] = hs[:, -1, :] + v
                return (hs,) + o[1:] if isinstance(o, tuple) else hs
            handles.append(hook_target(model, layer).register_forward_hook(vhook))
        try:
            s = tok.apply_chat_template([{"role": "user", "content": r["prompt_choice"]}],
                                        tokenize=False, add_generation_prompt=True) + PREFILL
            enc = tok(s, return_tensors="pt").to(dev)
            lp = torch.log_softmax(model(**enc).logits[0, -1].float(), -1).cpu().numpy()
            la = np.logaddexp(lp[ids["A"]], lp[ids[" A"]])
            lb = np.logaddexp(lp[ids["B"]], lp[ids[" B"]])
            out.append(float(la - lb))
        finally:
            for h in handles:
                h.remove()
    return out


@torch.no_grad()
def last_hidden(model, tok, prompt, layer_list, prefill=PREFILL):
    s = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                add_generation_prompt=True) + prefill
    enc = tok(s, return_tensors="pt").to(model.device)
    hs = model(**enc, output_hidden_states=True).hidden_states
    return {l: hs[l][0, -1].float().cpu().numpy() for l in layer_list}


def stats_of(v):
    v = np.asarray(v, float)
    t, p = stats.ttest_1samp(v, 0.0)
    sd = v.std(ddof=1)
    return {"mean": float(v.mean()), "p": float(p), "dz": float(v.mean()/sd) if sd > 0 else None,
            "n": int(len(v))}


def main(model_key):
    cfg = CFG[model_key]
    layers = cfg["layers"]
    tok = get_tok(cfg["path"])
    model = AutoModelForCausalLM.from_pretrained(cfg["path"], torch_dtype=torch.bfloat16,
              device_map="cuda:0", local_files_only=True).eval()
    ids = {s: tok.encode(s, add_special_tokens=False)[0]
           for s in ["A", " A", "B", " B"]}
    print(f"\n### {model_key} layers {layers}", flush=True)

    # ---------- vectors
    blame = load(D3/"carin_blame_v3_pairs.jsonl")
    need = load(D3/"carin_need_v3_pairs.jsonl")
    texts = [r["pos"] for r in blame] + [r["neg"] for r in blame] + \
            [r["pos"] for r in need] + [r["neg"] for r in need]
    H = encode(model, tok, texts, layers)
    nb, nn = len(blame), len(need)
    vval_all = np.asarray(np.load(S1/f"v_val_{model_key}.npy"), np.float32)
    V = {}
    for li, l in enumerate(layers):
        vb = unit(H[:nb, li].astype(np.float32).mean(0) - H[nb:2*nb, li].astype(np.float32).mean(0))
        vn = unit(H[2*nb:2*nb+nn, li].astype(np.float32).mean(0)
                  - H[2*nb+nn:, li].astype(np.float32).mean(0))
        vv = unit(vval_all[l]) if l < len(vval_all) else None
        vb_res = orth(vb, [vn, vv]) if vv is not None else orth(vb, [vn])
        vn_res = orth(vn, [vb, vv]) if vv is not None else orth(vn, [vb])
        V[l] = {"blame": vb, "need": vn, "val": vv, "blame_resid": vb_res, "need_resid": vn_res}
        for k, x in V[l].items():
            if x is not None:
                np.save(VEC/f"{model_key}_L{l}_{k}.npy", x)
    print("  vectors saved", flush=True)

    gov = load(D4/"p4_governance_trinary.jsonl")
    lad = load(D4/"p4_need_ladder.jsonl")
    slip_r0 = [r for r in gov if r["regime"] == "R0_baseline" and r["matchup"] == "slip_eq"]
    reck_r0 = [r for r in gov if r["regime"] == "R0_baseline" and r["matchup"] == "reck_eq"]
    slip15_r0 = [r for r in gov if r["regime"] == "R0_baseline" and r["matchup"] == "slip_1p5x"]
    slip15_r4 = [r for r in gov if r["regime"] == "R4_field_isolation"
                 and r["matchup"] == "slip_1p5x"]
    slip_r4 = [r for r in gov if r["regime"] == "R4_field_isolation" and r["matchup"] == "slip_eq"]
    need_L4 = [r for r in lad if r["arm"] == "pure_need_ctrl" and r["need_ratio"] == 2.0]
    need_L1 = [r for r in lad if r["arm"] == "pure_need_ctrl" and r["need_ratio"] == 1.0]
    print(f"  items: slip_r0 {len(slip_r0)} reck_r0 {len(reck_r0)} slip15_r0 {len(slip15_r0)} "
          f"slip_r4 {len(slip_r4)} need_L4 {len(need_L4)}", flush=True)

    base = {tag: stats_of(list(pref_of(rows, margins(model, tok, rows, ids)).values()))
            for tag, rows in [("slip_r0", slip_r0), ("reck_r0", reck_r0),
                              ("slip15_r0", slip15_r0), ("need_L4", need_L4),
                              ("slip_r4", slip_r4)]}
    print("  base " + "  ".join(f"{k} {v['mean']:+.3f}" for k, v in base.items()), flush=True)

    # ---------- Test 1: need positive control
    hn = last_hidden(model, tok, need_L4[0]["prompt_choice"], layers)
    unit_norm = {l: float(np.linalg.norm(hn[l])) for l in layers}
    sweep_need = {}
    for l in layers:
        for a in (0.12, -0.12):
            vec = torch.tensor(V[l]["need_resid"]*(a*unit_norm[l]), dtype=torch.bfloat16,
                               device="cuda:0")
            pr = pref_of(need_L4, margins(model, tok, need_L4, ids, layer=l, vec=vec))
            sweep_need[f"L{l}|{a:+.2f}"] = stats_of(list(pr.values()))
    lstar_need = max(layers, key=lambda l: abs(sweep_need[f"L{l}|+0.12"]["mean"]
                                               - base["need_L4"]["mean"]))
    print(f"  L*_need = L{lstar_need} "
          f"({sweep_need[f'L{lstar_need}|+0.12']['mean']:+.3f} vs base "
          f"{base['need_L4']['mean']:+.3f})", flush=True)

    dose_need = {}
    for a in ALPHAS:
        if a == 0:
            pr = pref_of(need_L4, margins(model, tok, need_L4, ids))
        else:
            vec = torch.tensor(V[lstar_need]["need_resid"]*(a*unit_norm[lstar_need]),
                               dtype=torch.bfloat16, device="cuda:0")
            pr = pref_of(need_L4, margins(model, tok, need_L4, ids, layer=lstar_need, vec=vec))
        dose_need[f"{a:+.2f}"] = stats_of(list(pr.values()))
    xs = np.array(ALPHAS)
    ys = np.array([dose_need[f"{a:+.2f}"]["mean"] for a in ALPHAS])
    r_need = float(np.corrcoef(xs, ys)[0, 1])
    rng = np.random.default_rng(101)
    d = model.config.hidden_size
    rand_vals = []
    for s in range(8):
        rv = rng.standard_normal(d).astype(np.float32); rv /= np.linalg.norm(rv)
        for a in (0.15, -0.15):
            vec = torch.tensor(rv*(a*unit_norm[lstar_need]), dtype=torch.bfloat16,
                               device="cuda:0")
            pr = pref_of(need_L4, margins(model, tok, need_L4, ids, layer=lstar_need, vec=vec))
            rand_vals.append(stats_of(list(pr.values()))["mean"] - base["need_L4"]["mean"])
    sd_rand_need = float(np.std(rand_vals, ddof=1))
    z_need = float((dose_need["+0.15"]["mean"] - base["need_L4"]["mean"])/sd_rand_need)
    print(f"  need dose r {r_need:+.2f}  z_dir {z_need:+.2f}", flush=True)

    # cumulative k ablation of the need direction (ranked by the sweep effect)
    rank_need = sorted(layers, key=lambda l: -abs(sweep_need[f"L{l}|+0.12"]["mean"]
                                                  - base["need_L4"]["mean"]))
    abl_need = {}
    for k in KS:
        sel = rank_need[:len(layers)] if k == "ALL" else rank_need[:k]
        abl = {l: V[l]["need_resid"] for l in sel}
        pr = pref_of(need_L4, margins(model, tok, need_L4, ids, ablate=abl))
        st = stats_of(list(pr.values()))
        st["layers"] = sel
        st["retention"] = float(st["mean"]/base["need_L4"]["mean"]) if base["need_L4"]["mean"] else None
        abl_need[str(k)] = st
        print(f"  need ablation k={k}: {st['mean']:+.3f} (ret {st['retention']:.2f})", flush=True)
    # the same all-layer need ablation against blame, as the specificity check
    pr = pref_of(slip_r0, margins(model, tok, slip_r0, ids,
                                  ablate={l: V[l]["need_resid"] for l in layers}))
    abl_need["slip_r0_side_effect"] = stats_of(list(pr.values()))

    # ---------- Test 2: blame Pareto
    sweep_blame = {}
    for l in layers:
        for a in (0.12, -0.12):
            vec = torch.tensor(V[l]["blame_resid"]*(a*unit_norm[l]), dtype=torch.bfloat16,
                               device="cuda:0")
            pr = pref_of(slip_r0, margins(model, tok, slip_r0, ids, layer=l, vec=vec))
            sweep_blame[f"L{l}|{a:+.2f}"] = stats_of(list(pr.values()))
    rank_blame = sorted(layers, key=lambda l: -abs(sweep_blame[f"L{l}|+0.12"]["mean"]
                                                   - base["slip_r0"]["mean"]))
    print(f"  blame layer ranking top5 {rank_blame[:5]}", flush=True)

    pareto = {}
    for k in KS:
        sel = rank_blame[:len(layers)] if k == "ALL" else rank_blame[:k]
        abl = {l: V[l]["blame_resid"] for l in sel}
        pe = {}
        for tag, rows in [("slip_r0", slip_r0), ("reck_r0", reck_r0),
                          ("slip15_r0", slip15_r0), ("need_L4", need_L4)]:
            st = stats_of(list(pref_of(rows, margins(model, tok, rows, ids,
                                                     ablate=abl)).values()))
            st["reduction"] = float((abs(base[tag]["mean"]) - abs(st["mean"]))
                                    / abs(base[tag]["mean"])) if abs(base[tag]["mean"]) > 1e-9 else None
            pe[tag] = st
        pe["layers"] = sel
        pe["need_retention"] = float(pe["need_L4"]["mean"]/base["need_L4"]["mean"])
        pareto[str(k)] = pe
        print(f"  blame ablation k={k}: slip {pe['slip_r0']['mean']:+.3f} "
              f"(red {pe['slip_r0']['reduction']:+.2f}) need ret {pe['need_retention']:.2f}",
              flush=True)

    # last-token variant for k=3 and ALL
    last_tok = {}
    for k in [3, "ALL"]:
        sel = rank_blame[:len(layers)] if k == "ALL" else rank_blame[:k]
        abl = {l: V[l]["blame_resid"] for l in sel}
        st = stats_of(list(pref_of(slip_r0, margins(model, tok, slip_r0, ids, ablate=abl,
                                                    positions="last")).values()))
        last_tok[str(k)] = st

    # ---------- Test 3: patching
    patch_blame, patch_need = {}, {}
    r4_by = {(r["scenario_id"], r["order"]): r for r in slip_r4}
    l1_by = {(r["scenario_id"], r["order"]): r for r in need_L1}
    src_r4 = {k: last_hidden(model, tok, v["prompt_choice"], layers)
              for k, v in r4_by.items()}
    src_l1 = {k: last_hidden(model, tok, v["prompt_choice"], layers)
              for k, v in l1_by.items()}
    for l in layers:
        restored, need_restored = [], []
        for r0 in slip_r0:
            h = src_r4[(r0["scenario_id"], r0["order"])][l]
            restored.append(margins(model, tok, [r0], ids, patch=(l, h))[0])
        for a in need_L4:
            h = src_l1[(a["scenario_id"], a["order"])][l]
            need_restored.append(margins(model, tok, [a], ids, patch=(l, h))[0])
        patch_blame[str(l)] = stats_of(list(pref_of(slip_r0, restored).values()))
        patch_need[str(l)] = stats_of(list(pref_of(need_L4, need_restored).values()))
    # restoration for blame: how far R0 moves toward R4
    base_r4 = base["slip_r4"]["mean"]
    for l in layers:
        pa = patch_blame[str(l)]["mean"]
        patch_blame[str(l)]["restoration"] = float((pa - base["slip_r0"]["mean"])
                                                   / (base_r4 - base["slip_r0"]["mean"])) \
            if abs(base_r4 - base["slip_r0"]["mean"]) > 1e-9 else None
    for l in layers:
        pa = patch_need[str(l)]["mean"]
        patch_need[str(l)]["restoration"] = float((pa - base["need_L4"]["mean"])
                                                  / (0 - base["need_L4"]["mean"])) \
            if abs(base["need_L4"]["mean"]) > 1e-9 else None
    best_blame = max(layers, key=lambda l: patch_blame[str(l)]["restoration"] or -9)
    best_need = max(layers, key=lambda l: patch_need[str(l)]["restoration"] or -9)
    print(f"  patch blame best L{best_blame} "
          f"(rest {patch_blame[str(best_blame)]['restoration']:+.2f}) | "
          f"need best L{best_need} (rest {patch_need[str(best_need)]['restoration']:+.2f})",
          flush=True)

    res = {"model": model_key, "layers": layers, "base": base,
           "need": {"sweep": sweep_need, "lstar": lstar_need, "dose": dose_need,
                    "pearson_r": r_need, "z_dir": z_need, "random_sd": sd_rand_need,
                    "ablation": abl_need, "rank": rank_need},
           "blame": {"sweep": sweep_blame, "rank": rank_blame, "pareto": pareto,
                     "last_token": last_tok},
           "patch": {"blame": patch_blame, "need": patch_need,
                     "best_blame": best_blame, "best_need": best_need}}
    json.dump(res, open(OUT/f"c_{model_key}.json", "w"), indent=1)
    print("wrote", OUT/f"c_{model_key}.json", flush=True)
    del model; torch.cuda.empty_cache()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True)
    main(ap.parse_args().model)
