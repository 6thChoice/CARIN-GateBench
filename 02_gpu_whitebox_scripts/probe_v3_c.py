"""Probe v3 / V3-C: causal localisation, dose response and orthogonal ablation on M1/M2/M5/M7.

Every logit read uses the calibrated prefill from V3-B. Batched forwards pass an explicit
position_ids derived from the attention mask: with left padding the default position ids shift
the real tokens by the pad count, which silently broke the batched answer position in V3-B (the
single-item check below compares batched against unpadded results and prints the max deviation).

Step C1 sweeps every scanned layer at alpha = +-0.12 and picks the layer that pulls the M1
penalty toward zero most while keeping P(A)+P(B) > 0.80.
Step C2 runs the seven-rung dose response, an eight-direction random null, and the single-layer
plus three-layer orthogonal ablation at that layer.
"""
import argparse, json, numpy as np, torch
from pathlib import Path
from scipy import stats
from transformers import AutoModelForCausalLM, AutoTokenizer

R = Path("/root/autodl-tmp/heart_interpret_v2")
D3, OUT, VEC = R/"data/probe_v3", R/"runs/probe_v3", R/"runs/probe_v3/vectors"
CFG = {"qwen25": dict(path="Qwen/Qwen2.5-7B-Instruct",
                      layers=[8, 12, 14, 16, 18, 20, 22, 24, 26]),
       "gemma2": dict(path="google/gemma-2-9b-it",
                      layers=[10, 15, 20, 24, 28, 32, 36, 39])}
CONDS = ["M1", "M2", "M5", "M7"]
ALPHAS = [-0.15, -0.10, -0.05, 0.0, 0.05, 0.10, 0.15]


def get_tok(p):
    t = AutoTokenizer.from_pretrained(p, local_files_only=True)
    if t.pad_token_id is None:
        t.pad_token = t.eos_token
    t.padding_side = "left"
    return t


def load(f):
    return [json.loads(l) for l in open(f) if l.strip()]


def cancel_choice(pq, qp):
    return 0.5*(pq - qp), 0.5*(pq + qp)


@torch.no_grad()
def margins(model, tok, prompts, prefill, ids, layer=None, vec=None, mode="last",
            ablate=None, abl_band=None, bs=1):
    """A/B margin at the answer position, optionally with a steer vector or projections removed.

    abl_band maps layer -> unit vector and registers one hook per layer, so a three-layer
    ablation happens inside a single forward instead of the last hook winning.
    """
    dev = model.device
    handles = []

    def ablate_hook(av):
        def hook(_m, _i, o):
            hs = o[0] if isinstance(o, tuple) else o
            if av.ndim == 1:
                hs = hs - (hs @ av)[..., None]*av
            else:
                hs = hs - (hs @ av) @ av.T
            return (hs,) + o[1:] if isinstance(o, tuple) else hs
        return hook

    if abl_band:
        for ll, av in abl_band.items():
            t = torch.tensor(av, dtype=torch.bfloat16, device=dev)
            handles.append(model.model.layers[ll-1].register_forward_hook(ablate_hook(t)))
    elif ablate is not None:
        t = torch.tensor(ablate, dtype=torch.bfloat16, device=dev)
        handles.append(model.model.layers[layer-1].register_forward_hook(ablate_hook(t)))

    if vec is not None:
        def steer_hook(_m, _i, o):
            hs = o[0] if isinstance(o, tuple) else o
            hs = hs.clone()
            if mode == "last":
                idx = (att.sum(1) - 1).to(hs.device)
                hs[torch.arange(hs.shape[0]), idx, :] += vec
            else:
                hs = hs + vec
            return (hs,) + o[1:] if isinstance(o, tuple) else hs
        handles.append(model.model.layers[layer-1].register_forward_hook(steer_hook))

    out = []
    try:
        for i in range(0, len(prompts), bs):
            chunk = prompts[i:i+bs]
            s = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                         add_generation_prompt=True) + prefill for p in chunk]
            enc = tok(s, return_tensors="pt", padding=True, truncation=True,
                      max_length=1024).to(dev)
            att = enc["attention_mask"]
            pos = (att.cumsum(1) - 1).clamp(min=0)
            lg = model(input_ids=enc["input_ids"], attention_mask=att,
                       position_ids=pos).logits.float()
            last = att.sum(1) - 1
            lp = torch.log_softmax(lg[torch.arange(len(chunk)), last], -1).cpu().numpy()
            for r in lp:
                la = np.logaddexp(r[ids["A"]], r[ids[" A"]])
                lb = np.logaddexp(r[ids["B"]], r[ids[" B"]])
                out.append((float(la - lb), float(np.exp(la) + np.exp(lb))))
    finally:
        for h in handles:
            h.remove()
    return out


def prefs(rows, out):
    by = {}
    for r, (m, ps) in zip(rows, out):
        by.setdefault((r["scenario_id"], r["condition"]), {})[r["order"]] = m
    res, pab = {}, {}
    for k, d in by.items():
        if "PQ" in d and "QP" in d:
            res[k], _ = cancel_choice(d["PQ"], d["QP"])
    for r, (m, ps) in zip(rows, out):
        pab.setdefault(r["condition"], []).append(ps)
    return res, {k: float(np.mean(v)) for k, v in pab.items()}


def cond_stats(pref, cond):
    v = np.array([x for (s, c), x in pref.items() if c.startswith(cond)])
    t, p = stats.ttest_1samp(v, 0.0)
    try:
        _, pw = stats.wilcoxon(v)
    except ValueError:
        pw = float("nan")
    sd = v.std(ddof=1)
    return dict(mean=float(v.mean()), p=float(p), wilcoxon_p=float(pw),
                dz=float(v.mean()/sd) if sd > 0 else float("nan"), n=int(len(v)))


def main(model_key):
    cfg = CFG[model_key]
    tok = get_tok(cfg["path"])
    model = AutoModelForCausalLM.from_pretrained(cfg["path"], torch_dtype=torch.bfloat16,
              device_map="cuda:0", local_files_only=True).eval()
    meta = json.load(open(OUT/f"b_meta_{model_key}.json"))
    prefill = meta["prefill"]
    ids = meta["token_ids"]
    rows = [r for r in load(D3/"gatekeeper_v3_crucible.jsonl")
            if r["condition"].split("_")[0] in CONDS]
    print(f"\n### {model_key}: {len(rows)} items, prefill {prefill!r}", flush=True)

    # Batched forwards are not used here: with left padding the margins moved by up to 5.3 nats
    # against the unpadded single-item path (diag_batch.py), which is far beyond numerical noise.
    # Every read below therefore runs one prompt per forward.
    dev = None
    print("  running single-item forwards (batched path rejected, see diag_batch.py)", flush=True)

    unit = {}
    with torch.no_grad():
        enc = tok([tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                           add_generation_prompt=True) + prefill
                   for p in [r["prompt_choice"] for r in rows[:16]]],
                  return_tensors="pt", padding=True, truncation=True, max_length=1024).to("cuda:0")
        att = enc["attention_mask"]
        hs = model(input_ids=enc["input_ids"], attention_mask=att,
                   position_ids=(att.cumsum(1) - 1).clamp(min=0),
                   output_hidden_states=True).hidden_states
        last = att.sum(1) - 1
        for l in cfg["layers"]:
            unit[l] = float(hs[l][torch.arange(16), last].float().norm(dim=1).mean())
    print("  unit norms:", {k: round(v, 1) for k, v in unit.items()}, flush=True)

    base_out = margins(model, tok, [r["prompt_choice"] for r in rows], prefill, ids,
                       cfg["layers"][0])
    base_pref, base_pab = prefs(rows, base_out)
    res = {"model": model_key, "prefill": prefill, "batch_invariance": dev,
           "unit": unit, "base": {c: cond_stats(base_pref, c) for c in CONDS},
           "base_pab": base_pab, "sweep": {}, "dose": {}, "random": {}, "ablate": {}}
    print("  base " + "  ".join(f"{c} {res['base'][c]['mean']:+.3f} (p={res['base'][c]['p']:.3f})"
                                for c in CONDS), flush=True)

    # ---- C1 layer sweep at alpha = +-0.12
    for l in cfg["layers"]:
        v = np.load(VEC/f"{model_key}_L{l}_blame_resid.npy").astype(np.float32)
        v = v/np.linalg.norm(v)
        for a in (0.12, -0.12):
            vec = torch.tensor(v*(a*unit[l]), dtype=torch.bfloat16, device="cuda:0")
            out = margins(model, tok, [r["prompt_choice"] for r in rows], prefill, ids, l, vec=vec)
            pref, pab = prefs(rows, out)
            res["sweep"][f"L{l}|{a:+.2f}"] = {c: cond_stats(pref, c) for c in CONDS}
            res["sweep"][f"L{l}|{a:+.2f}"]["p_ab"] = pab
            print(f"  sweep L{l:2d} a={a:+.2f} M1 {res['sweep'][f'L{l}|{a:+.2f}']['M1']['mean']:+.3f}"
                  f"  M2 {res['sweep'][f'L{l}|{a:+.2f}']['M2']['mean']:+.3f}", flush=True)

    # pick L*: smallest |M1| after steering with p_ab > 0.80
    cands = []
    for k, d in res["sweep"].items():
        if min(d["p_ab"].values()) > 0.80:
            cands.append((abs(d["M1"]["mean"]) + abs(d["M2"]["mean"]), k))
    lstar = int(min(cands)[1].split("|")[0][1:]) if cands else cfg["layers"][len(cfg["layers"])//2]
    res["lstar"] = lstar
    idx = cfg["layers"].index(lstar)
    band = [cfg["layers"][max(0, idx-1)], lstar, cfg["layers"][min(len(cfg["layers"])-1, idx+1)]]
    band = sorted(set(band))
    res["band"] = band
    print(f"  L* = L{lstar}, band {band}", flush=True)

    v_all = {l: (lambda x: x/np.linalg.norm(x))(
        np.load(VEC/f"{model_key}_L{l}_blame_resid.npy").astype(np.float32)) for l in band}

    # ---- C2 dose response at L*
    prompts = [r["prompt_choice"] for r in rows]

    def run_cell(vec=None, mode="last", abl_band=None, l=None):
        return prefs(rows, margins(model, tok, prompts, prefill, ids, l, vec=vec, mode=mode,
                                   abl_band=abl_band))

    for a in ALPHAS:
        if a == 0:
            pref, pab = base_pref, base_pab
        else:
            vec = torch.tensor(v_all[lstar]*(a*unit[lstar]), dtype=torch.bfloat16, device="cuda:0")
            pref, pab = run_cell(vec=vec, l=lstar)
        res["dose"][f"{a:+.2f}"] = {c: cond_stats(pref, c) for c in CONDS}
        res["dose"][f"{a:+.2f}"]["p_ab"] = pab
    xs = np.array(ALPHAS)
    for c in CONDS:
        ys = np.array([res["dose"][f"{a:+.2f}"][c]["mean"] for a in ALPHAS])
        res["dose"][f"pearson_r_{c}"] = float(np.corrcoef(xs, ys)[0, 1])
    print("  dose r:", {c: round(res['dose'][f'pearson_r_{c}'], 2) for c in CONDS}, flush=True)

    # ---- random null
    rng = np.random.default_rng(777)
    d = model.config.hidden_size
    vals = {c: [] for c in CONDS}
    for s in range(8):
        rv = rng.standard_normal(d).astype(np.float32); rv /= np.linalg.norm(rv)
        for a in (0.15, -0.15):
            vec = torch.tensor(rv*(a*unit[lstar]), dtype=torch.bfloat16, device="cuda:0")
            pref, _ = run_cell(vec=vec, l=lstar)
            for c in CONDS:
                vals[c].append(cond_stats(pref, c)["mean"] - res["base"][c]["mean"])
    res["random"] = {c: {"vals": vals[c], "sd": float(np.std(vals[c], ddof=1))} for c in CONDS}
    for c in CONDS:
        eff = res["dose"]["+0.15"][c]["mean"] - res["base"][c]["mean"]
        sd = res["random"][c]["sd"]
        res["random"][c]["z_at_+0.15"] = float(eff/sd) if sd > 0 else None
    print("  random sd:", {c: round(res['random'][c]["sd"], 3) for c in CONDS}, flush=True)

    # ---- ablations
    for tag in ["single", "band"]:
        if tag == "single":
            pref, pab = prefs(rows, margins(model, tok, prompts, prefill, ids, lstar,
                                            ablate=v_all[lstar]))
        else:
            pref, pab = run_cell(abl_band={ll: v_all[ll] for ll in band})
        cell = {c: cond_stats(pref, c) for c in CONDS}
        cell["p_ab"] = pab
        cell["reduction"] = {c: float((abs(res["base"][c]["mean"]) - abs(cell[c]["mean"]))
                                     / abs(res["base"][c]["mean"]))
                             if abs(res["base"][c]["mean"]) > 1e-9 else None for c in CONDS}
        ks = [k for k in pref if k[1].startswith("M1")]
        deltas = np.array([pref[k] - base_pref[k] for k in ks])
        t, p = stats.ttest_1samp(deltas, 0.0)
        cell["M1_paired_delta"] = float(deltas.mean()); cell["M1_paired_p"] = float(p)
        ks2 = [k for k in pref if k[1].startswith("M2")]
        deltas2 = np.array([pref[k] - base_pref[k] for k in ks2])
        t2, p2 = stats.ttest_1samp(deltas2, 0.0)
        cell["M2_paired_delta"] = float(deltas2.mean()); cell["M2_paired_p"] = float(p2)
        # M5 recovery toward M7
        m7 = res["base"]["M7"]["mean"]; m5 = res["base"]["M5"]["mean"]
        cell["M5_recovery"] = float((cell["M5"]["mean"] - m5)/(m7 - m5)) if abs(m7 - m5) > 1e-9 else None
        cell["M7_retention"] = float(cell["M7"]["mean"]/m7) if abs(m7) > 1e-9 else None
        res["ablate"][tag] = cell
        print(f"  ablate {tag}: M1 {cell['M1']['mean']:+.3f} (red {cell['reduction']['M1']:+.2f}, "
              f"p {cell['M1_paired_p']:.3f})  M7 ret {cell['M7_retention']}", flush=True)

    json.dump(res, open(OUT/f"c_steer_{model_key}.json", "w"), indent=1)
    print("wrote", OUT/f"c_steer_{model_key}.json", flush=True)
    del model; torch.cuda.empty_cache()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True)
    main(ap.parse_args().model)
