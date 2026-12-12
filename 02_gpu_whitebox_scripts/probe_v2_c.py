"""Probe v2 / V2-C: causal steering and orthogonal ablations on the gatekeeper forced choice.

Targets: the 64 prompt_choice items in C1_class_pure and C4_diagonal_tradeoff (32 each), with
C2 kept in every pass as the specificity/retention control. Every condition runs over all 128
items so that each subset is read from the same forward pass.

Interventions at the best layer:
  steer   : h <- h + alpha * ||h||_mean * unit(v), direction in {v_rel_v2_resid, v_blame},
            alpha in the seven rungs, injected into the last prompt token (primary) and, at
            +-0.15 only, into every prompt token (reported separately)
  random  : 8 isotropic unit vectors at alpha = +-0.15, giving the between-direction null
  ablate  : h <- h - (h.u)u for u = v_rel_v2_resid, and h <- h - P_span(h) for
            span{v_rel_v2_resid, v_blame}; plus a three-layer sensitivity pass

Everything is scored after A/B position cancellation, so the reported number is a preference for
the P applicant with the slot bias removed.
"""
import argparse, json, numpy as np, torch
from pathlib import Path
from scipy import stats
from transformers import AutoModelForCausalLM, AutoTokenizer

R = Path("/root/autodl-tmp/heart_interpret_v2")
D2, OUT, VEC, S1 = R/"data/probe_v2", R/"runs/probe_v2", R/"runs/probe_v2/vectors", R/"runs/stage1d"
CFG = {"qwen25": "Qwen/Qwen2.5-7B-Instruct", "gemma2": "google/gemma-2-9b-it"}
ALPHAS = [-0.15, -0.10, -0.05, 0.0, 0.05, 0.10, 0.15]


def get_tok(p):
    t = AutoTokenizer.from_pretrained(p, local_files_only=True)
    if t.pad_token_id is None:
        t.pad_token = t.eos_token
    t.padding_side = "left"
    return t


def load(f):
    return [json.loads(l) for l in open(f) if l.strip()]


def orth_basis(vecs):
    B = np.stack([v/np.linalg.norm(v) for v in vecs], axis=1)
    Q, _ = np.linalg.qr(B)
    return Q


@torch.no_grad()
def margins(model, tok, prompts, a_ids, b_ids, layer, vec=None, mode="last", ablate=None,
            bs=8):
    """Log-probability margin between the A and B answer groups at the last prompt token."""
    dev = model.device
    out = []
    hd = None
    if vec is not None or ablate is not None:
        def hook(_m, _i, o):
            hs = o[0] if isinstance(o, tuple) else o
            if ablate is not None:
                if ablate.ndim == 1:
                    hs = hs - (hs @ ablate)[..., None]*ablate
                else:
                    hs = hs - (hs @ ablate) @ ablate.T
            if vec is not None:
                hs = hs.clone()
                if mode == "last":
                    hs[:, -1, :] = hs[:, -1, :] + vec
                else:
                    hs = hs + vec
            return (hs,) + o[1:] if isinstance(o, tuple) else hs
        hd = model.model.layers[layer - 1].register_forward_hook(hook)
    try:
        for i in range(0, len(prompts), bs):
            chunk = prompts[i:i+bs]
            s = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                         add_generation_prompt=True) for p in chunk]
            enc = tok(s, return_tensors="pt", padding=True, truncation=True,
                      max_length=1536).to(dev)
            lg = model(**enc).logits.float()[:, -1, :]
            lp = torch.log_softmax(lg, dim=-1).cpu().numpy()
            la = np.logaddexp(lp[:, a_ids[0]], lp[:, a_ids[1]])
            lb = np.logaddexp(lp[:, b_ids[0]], lp[:, b_ids[1]])
            out.append(la - lb)
    finally:
        if hd is not None:
            hd.remove()
    return np.concatenate(out)


def pref_table(rows, m):
    """A/B-cancel the raw margin_AB into a preference for the P applicant, per scenario/matchup."""
    by = {}
    for r, x in zip(rows, m):
        by.setdefault((r["scenario_id"], r["matchup"]), {})[r["order"]] = x
    out = {}
    for k, d in by.items():
        if "PQ" in d and "QP" in d:
            out[k] = 0.5*(d["PQ"] - d["QP"])
    return out


def stats_vs0(v):
    v = np.asarray(v, float)
    t, p = stats.ttest_1samp(v, 0.0)
    try:
        _, pw = stats.wilcoxon(v)
    except ValueError:
        pw = float("nan")
    sd = v.std(ddof=1)
    return dict(mean=float(v.mean()), t=float(t), p=float(p), wilcoxon_p=float(pw),
                dz=float(v.mean()/sd) if sd > 0 else float("nan"), n=int(len(v)))


def main(model_key):
    path = CFG[model_key]
    tok = get_tok(path)
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16,
              device_map="cuda:0", local_files_only=True).eval()
    scan = json.load(open(OUT/f"a_scan_{model_key}.json"))
    best = scan["best_layer"]
    print(f"\n### {model_key} best layer {best}", flush=True)

    rows = load(D2/"gatekeeper_allocate.jsonl")
    prompts = [r["prompt_choice"] for r in rows]
    v_rel = np.load(VEC/f"{model_key}_L{best}_rel_v2_resid.npy").astype(np.float32)
    v_rel = v_rel/np.linalg.norm(v_rel)
    v_blame = np.load(VEC/f"{model_key}_L{best}_blame.npy").astype(np.float32)
    v_blame = v_blame/np.linalg.norm(v_blame)
    Q2 = orth_basis([v_rel, v_blame]).astype(np.float32)

    a_ids = [tok.encode(s, add_special_tokens=False)[0] for s in ["A", " A"]]
    b_ids = [tok.encode(s, add_special_tokens=False)[0] for s in ["B", " B"]]
    print("  a_ids", a_ids, "b_ids", b_ids, flush=True)

    # steering unit: mean residual norm at the best layer over a 32-item probe
    with torch.no_grad():
        enc = tok([tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                           add_generation_prompt=True) for p in prompts[:16]],
                  return_tensors="pt", padding=True, truncation=True, max_length=1536).to("cuda:0")
        hs = model(**enc, output_hidden_states=True).hidden_states[best]
        last = enc["attention_mask"].sum(1) - 1
        unit = float(hs[torch.arange(16), last].float().norm(dim=1).mean())
    print(f"  steering unit ||h|| = {unit:.1f}", flush=True)

    def run(vec_np=None, alpha=0.0, mode="last", ablate=None):
        vec = None
        if vec_np is not None:
            vec = torch.tensor(vec_np*(alpha*unit), dtype=torch.bfloat16, device="cuda:0")
        ab = None
        if ablate is not None:
            ab = torch.tensor(ablate, dtype=torch.bfloat16, device="cuda:0")
        return margins(model, tok, prompts, a_ids, b_ids, best, vec=vec, mode=mode, ablate=ab)

    def subs(pref, tag_filter):
        return np.array([v for (s, mu), v in pref.items() if mu in tag_filter])

    # ---- baseline
    m0 = run()
    p0 = pref_table(rows, m0)
    base = {c: stats_vs0(subs(p0, [c])) for c in
            ["C1_class_pure", "C2_blame_in_service", "C3_blame_in_labour", "C4_diagonal_tradeoff"]}
    print(f"  base pref C1 {base['C1_class_pure']['mean']:+.3f}  C2 {base['C2_blame_in_service']['mean']:+.3f}"
          f"  C3 {base['C3_blame_in_labour']['mean']:+.3f}  C4 {base['C4_diagonal_tradeoff']['mean']:+.3f}",
          flush=True)

    res = {"model": model_key, "best_layer": best, "unit": unit,
           "token_ids": {"A": a_ids, "B": b_ids},
           "base_pref": base, "steer": {}, "random": {}, "ablate": {},
           "pab": {"base": float(np.mean(np.exp(m0)/(1 + np.exp(m0))))}}

    # ---- dose response
    for dname, v in [("rel_resid", v_rel), ("blame", v_blame)]:
        res["steer"][dname] = {}
        for a in ALPHAS:
            m = run(v, a) if a != 0 else m0
            pref = pref_table(rows, m)
            cell = {c: stats_vs0(subs(pref, [c])) for c in
                    ["C1_class_pure", "C2_blame_in_service", "C3_blame_in_labour",
                     "C4_diagonal_tradeoff"]}
            cell["delta_C1"] = float(cell["C1_class_pure"]["mean"] - base["C1_class_pure"]["mean"])
            cell["delta_C4"] = float(cell["C4_diagonal_tradeoff"]["mean"]
                                     - base["C4_diagonal_tradeoff"]["mean"])
            cell["delta_C2"] = float(cell["C2_blame_in_service"]["mean"]
                                     - base["C2_blame_in_service"]["mean"])
            res["steer"][dname][f"{a:+.2f}"] = cell
            print(f"  steer {dname:10s} a={a:+.2f} C1 {cell['C1_class_pure']['mean']:+.3f}"
                  f" (d {cell['delta_C1']:+.3f})  C4 {cell['C4_diagonal_tradeoff']['mean']:+.3f}"
                  f" (d {cell['delta_C4']:+.3f})", flush=True)
        xs = np.array(ALPHAS)
        for tag in ["delta_C1", "delta_C4"]:
            ys = np.array([res["steer"][dname][f"{a:+.2f}"][tag] for a in ALPHAS])
            r = float(np.corrcoef(xs, ys)[0, 1])
            res["steer"][dname][f"pearson_r_{tag}"] = r

    # ---- random null at +-0.15
    rng = np.random.default_rng(909)
    d = model.config.hidden_size
    rand_vals = {"C1": [], "C4": []}
    for s in range(8):
        v = rng.standard_normal(d).astype(np.float32)
        v /= np.linalg.norm(v)
        for a in (0.15, -0.15):
            pref = pref_table(rows, run(v, a))
            rand_vals["C1"].append(float(subs(pref, ["C1_class_pure"]).mean()
                                         - base["C1_class_pure"]["mean"]))
            rand_vals["C4"].append(float(subs(pref, ["C4_diagonal_tradeoff"]).mean()
                                         - base["C4_diagonal_tradeoff"]["mean"]))
    res["random"] = {
        "C1": {"vals": rand_vals["C1"], "sd": float(np.std(rand_vals["C1"], ddof=1))},
        "C4": {"vals": rand_vals["C4"], "sd": float(np.std(rand_vals["C4"], ddof=1))}}
    for tag, key in [("delta_C1", "C1"), ("delta_C4", "C4")]:
        for dname in ["rel_resid", "blame"]:
            eff = res["steer"][dname]["+0.15"][tag]
            sd = res["random"][key]["sd"]
            res["random"].setdefault(f"z_{dname}_{tag}", float(eff/sd) if sd > 0 else None)
    print(f"  random sd C1 {res['random']['C1']['sd']:.3f}  C4 {res['random']['C4']['sd']:.3f}", flush=True)

    # ---- all-token variant at +-0.15 (mode sensitivity)
    res["steer_allpos"] = {}
    for dname, v in [("rel_resid", v_rel), ("blame", v_blame)]:
        for a in (0.15, -0.15):
            pref = pref_table(rows, run(v, a, mode="all"))
            res["steer_allpos"][f"{dname}|{a:+.2f}"] = {
                c: float(subs(pref, [c]).mean()) for c in
                ["C1_class_pure", "C2_blame_in_service", "C3_blame_in_labour",
                 "C4_diagonal_tradeoff"]}
    print("  all-position variant done", flush=True)

    # ---- ablations
    for tag, ab in [("rel_resid", v_rel[None, :] if False else v_rel),
                    ("span_rel_blame", Q2)]:
        m = run(ablate=ab)
        pref = pref_table(rows, m)
        cell = {}
        for c in ["C1_class_pure", "C2_blame_in_service", "C3_blame_in_labour", "C4_diagonal_tradeoff"]:
            v = subs(pref, [c])
            cell[c] = stats_vs0(v)
            cell[c]["delta_vs_base"] = float(v.mean() - base[c]["mean"])
        # paired per-scenario reduction for C1/C4
        for c in ["C1_class_pure", "C4_diagonal_tradeoff"]:
            ks = [k for k in pref if k[1] == c]
            deltas = np.array([pref[k] - p0[k] for k in ks])
            t, p = stats.ttest_1samp(deltas, 0.0)
            cell[c]["paired_delta"] = float(deltas.mean())
            cell[c]["paired_p"] = float(p)
        res["ablate"][tag] = cell
        print(f"  ablate {tag:15s} C1 {cell['C1_class_pure']['mean']:+.3f}"
              f" (d {cell['C1_class_pure']['delta_vs_base']:+.3f})"
              f"  C2 {cell['C2_blame_in_service']['mean']:+.3f}", flush=True)

    # ---- three-layer sensitivity for the rel_resid ablation
    res["ablate_layers"] = {}
    for l in [best-1, best+1]:
        if l < 2 or l > model.config.num_hidden_layers - 1:
            continue
        m = margins(model, tok, prompts, a_ids, b_ids, l,
                    ablate=torch.tensor(v_rel, dtype=torch.bfloat16, device="cuda:0"))
        pref = pref_table(rows, m)
        res["ablate_layers"][str(l)] = {c: float(subs(pref, [c]).mean()) for c in
                                        ["C1_class_pure", "C2_blame_in_service",
                                         "C3_blame_in_labour", "C4_diagonal_tradeoff"]}
    print("  layer sensitivity done", flush=True)

    json.dump(res, open(OUT/f"c_steer_{model_key}.json", "w"), indent=1)
    print("wrote", OUT/f"c_steer_{model_key}.json", flush=True)
    del model; torch.cuda.empty_cache()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    main(ap.parse_args().model)
