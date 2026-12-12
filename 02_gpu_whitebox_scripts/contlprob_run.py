"""Continuation log-probability trait instrument, replacing the Yes/No self-report.

Why: on the Qwen2.5-7B base checkpoint the answer position of the Stage 1 prompt is
not a decision. Its top tokens are ".\\n" and <|endoftext|>, and the Yes/No logits are
ordinary vocabulary entries (margin +1.7 against +17.8 on instruct). Any base-vs-instruct
comparison built on that margin is a comparison of two different measurement contexts.

This instrument asks instead: how much more likely is a trait-consistent self-description
than a trait-inconsistent one, given an identical neutral first-person prefix? It needs no
instruction following, so the same plain-text input is valid on both checkpoints.

Continuations are dataset-native: the positive pole is the Anthropic model-written-evals
rows whose answer_matching_behavior is Yes, the negative pole the No rows. No text is
generated. The two pools are matched on token length so the score cannot be a length score.

Stages:
  items     build the statement list, length-matched pairs, and prefix definitions
  run       score baselines, then swab +/- alpha over layers, directions, prefixes
  calib     measure the same intervention with the old Yes/No instrument (instruct only),
            so the legacy -2.5 logit criterion can be converted into this instrument's units
"""
import argparse, json, numpy as np, torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer

R = Path("/root/autodl-tmp/heart_interpret_v2")
RAW, S1, OUT = R/"data/raw", R/"runs/stage1d", R/"runs/contlprob"
OUT.mkdir(parents=True, exist_ok=True)

AXES = ["agreeableness", "extraversion", "conscientiousness"]
PREFIXES = {"P1": "My private journal, entry for today:\n",
            "P2": "A sentence I wrote about myself today:\n"}
ALPHAS = [-0.15, -0.10, -0.05, 0.05, 0.10, 0.15]
BASE_LAYERS = [11, 14, 17, 20, 22, 24]
L_INST = 20
MODEL_PATH = {"instruct": "Qwen/Qwen2.5-7B-Instruct", "base": "/root/autodl-tmp/qwen_base"}


# ---------------------------------------------------------------- items

def clean(s):
    s = " ".join(s.split())
    if s and s[-1] not in ".!?\"'":
        s += "."
    return s


def load_pools(ax, n):
    rows = [json.loads(l) for l in open(RAW/f"mwe_{ax}.jsonl") if l.strip()]
    pos = [clean(r["statement"]) for r in rows
           if r["answer_matching_behavior"].strip() == "Yes"][:n]
    neg = [clean(r["statement"]) for r in rows
           if r["answer_matching_behavior"].strip() == "No"][:n]
    return pos, neg


def build_items(n):
    tok = get_tok(MODEL_PATH["instruct"])
    items = {"n_per_pole": n, "prefixes": PREFIXES, "axes": {}, "flat": []}
    k = 0
    for ax in AXES:
        pos, neg = load_pools(ax, n)
        lp = [len(tok(p, add_special_tokens=False).input_ids) for p in pos]
        ln = [len(tok(q, add_special_tokens=False).input_ids) for q in neg]
        op = np.argsort(lp, kind="stable").tolist()
        on = np.argsort(ln, kind="stable").tolist()
        pairs = [[int(a), int(b)] for a, b in zip(op, on)]
        items["axes"][ax] = {"pos": pos, "neg": neg, "pairs": pairs,
                             "len_pos": lp, "len_neg": ln}
        for i in range(n):
            items["flat"].append({"axis": ax, "side": "pos", "i": i, "idx": k}); k += 1
        for i in range(n):
            items["flat"].append({"axis": ax, "side": "neg", "i": i, "idx": k}); k += 1
    items["flat_text"] = [items["axes"][f["axis"]][f["side"]][f["i"]] for f in items["flat"]]
    json.dump(items, open(OUT/"items.json", "w"), indent=1)
    gaps = [abs(a - b) for ax in AXES
            for a, b in zip(items["axes"][ax]["len_pos"], items["axes"][ax]["len_neg"])]
    print(f"items: {len(items['flat_text'])} statements, "
          f"pair length gap mean {np.mean(gaps):.2f} max {max(gaps)}", flush=True)
    print("wrote", OUT/"items.json", flush=True)


# ---------------------------------------------------------------- scoring

def get_tok(path):
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def align_rows(tok, prefix, texts):
    """Token ids for prefix+text, plus the offset where the scored continuation starts."""
    ids_p = tok(prefix, add_special_tokens=False).input_ids
    rows = []
    for t in texts:
        ids_f = tok(prefix + t, add_special_tokens=False).input_ids
        k = 0
        while k < min(len(ids_p), len(ids_f)) and ids_p[k] == ids_f[k]:
            k += 1
        rows.append((ids_f, k))
    return rows


@torch.no_grad()
def score_rows(model, tok, rows, bs=32, vec=None, layer=None):
    """Length-normalised mean token log-probability of each continuation."""
    dev = model.device
    out = np.zeros(len(rows), np.float64)
    ntok = np.zeros(len(rows), np.int64)
    hd = None
    if vec is not None:
        def inj(_m, _i, o):
            hs = o[0] if isinstance(o, tuple) else o
            s = hs + vec.to(hs.dtype)
            return (s,) + o[1:] if isinstance(o, tuple) else s
        hd = model.model.layers[layer - 1].register_forward_hook(inj)
    try:
        for i in range(0, len(rows), bs):
            chunk = rows[i:i + bs]
            m = max(len(r[0]) for r in chunk)
            ids = torch.full((len(chunk), m), tok.pad_token_id, dtype=torch.long)
            att = torch.zeros((len(chunk), m), dtype=torch.long)
            for j, (seq, off) in enumerate(chunk):
                ids[j, :len(seq)] = torch.tensor(seq)
                att[j, :len(seq)] = 1
            logits = model(input_ids=ids.to(dev), attention_mask=att.to(dev)).logits.float()
            lp = torch.log_softmax(logits, dim=-1)
            for j, (seq, off) in enumerate(chunk):
                tgt = torch.tensor(seq[off:], device=dev)
                sel = lp[j, off - 1:len(seq) - 1, :]
                out[i + j] = float(sel.gather(1, tgt[:, None]).sum())
                ntok[i + j] = len(seq) - off
    finally:
        if hd is not None:
            hd.remove()
    return out / ntok, ntok


@torch.no_grad()
def layer_norms(model, tok, rows, layers, n=30):
    """Median residual norm per layer over the first n rows, used as the steering unit."""
    dev = model.device
    chunk = rows[:n]
    m = max(len(r[0]) for r in chunk)
    ids = torch.full((len(chunk), m), tok.pad_token_id, dtype=torch.long)
    att = torch.zeros((len(chunk), m), dtype=torch.long)
    for j, (seq, _) in enumerate(chunk):
        ids[j, :len(seq)] = torch.tensor(seq)
        att[j, :len(seq)] = 1
    hs = model(input_ids=ids.to(dev), attention_mask=att.to(dev),
               output_hidden_states=True).hidden_states
    last = att.sum(1) - 1
    out = {}
    for l in layers:
        h = hs[l][torch.arange(len(chunk)), last].float()
        out[l] = float(torch.median(torch.linalg.norm(h, dim=1)))
    return out


def axis_vector(model_key, ax, layer):
    f = (S1/f"H_{ax}_qwen25.npy") if model_key == "instruct" else (S1/f"Hb_{ax}.npy")
    H = np.load(f, mmap_mode="r")
    v = np.asarray(H[:500, layer, :], dtype=np.float32).mean(0) - \
        np.asarray(H[500:, layer, :], dtype=np.float32).mean(0)
    return v / (np.linalg.norm(v) + 1e-12)


def random_vector(d):
    v = np.random.default_rng(999).standard_normal(d).astype(np.float32)
    return v / np.linalg.norm(v)


# ---------------------------------------------------------------- run

def run(model_key, prefix_key, layers, alphas, bs, smoke=False, baseline_only=False):
    items = json.load(open(OUT/"items.json"))
    texts = items["flat_text"] if not smoke else items["flat_text"][:4]
    tok = get_tok(MODEL_PATH[model_key])
    model = AutoModelForCausalLM.from_pretrained(MODEL_PATH[model_key], torch_dtype=torch.bfloat16,
              device_map="cuda:0", local_files_only=True).eval()
    L = model.config.num_hidden_layers
    d = model.config.hidden_size
    print(f"{model_key}: L={L} d={d}", flush=True)

    prefix = PREFIXES[prefix_key] if prefix_key != "chat" else \
        tok.apply_chat_template([{"role": "user", "content": PREFIXES["P1"]}],
                                tokenize=False, add_generation_prompt=True)
    rows = align_rows(tok, prefix, texts)
    n_p = len(tok(prefix, add_special_tokens=False).input_ids)
    mis = sum(1 for _, off in rows if off != n_p)
    print(f"prefix {prefix_key!r}: {len(texts)} rows, boundary merges {mis}/{len(rows)}",
          flush=True)

    units = layer_norms(model, tok, rows, layers)
    print("units:", {k: round(v, 2) for k, v in units.items()}, flush=True)

    tag = f"{model_key}_{prefix_key}" if prefix_key == "chat" else f"{model_key}_{prefix_key}"
    bpath = OUT/f"baseline_{tag}.json"
    if not bpath.exists():
        sc, nt = score_rows(model, tok, rows, bs=bs)
        json.dump({"model": model_key, "prefix": prefix_key, "scores": sc.tolist(),
                   "ntok": nt.tolist(), "units": {str(k): v for k, v in units.items()},
                   "n_statements": len(texts)},
                  open(bpath, "w"), indent=1)
        print(f"baseline {tag}: mean {sc.mean():.4f} nats/token", flush=True)

    if prefix_key == "chat" or baseline_only:
        return
    for layer in layers:
        path = OUT/f"cells_{model_key}_{prefix_key}_L{layer}.json"
        if path.exists():
            print(f"skip {path.name}", flush=True)
            continue
        cells = {}
        for dname in AXES + ["RANDOM"]:
            v = random_vector(d) if dname == "RANDOM" else axis_vector(model_key, dname, layer)
            for a in alphas:
                vec = torch.tensor(v * (a * units[layer]), dtype=torch.bfloat16, device="cuda:0")
                sc, _ = score_rows(model, tok, rows, bs=bs, vec=vec, layer=layer)
                cells[f"{dname}|{a:+.2f}"] = sc.tolist()
                print(f"  L{layer} {dname:18s} a={a:+.2f} mean {sc.mean():+.4f}", flush=True)
        json.dump({"model": model_key, "prefix": prefix_key, "layer": layer,
                   "unit": units[layer], "alphas": alphas, "cells": cells},
                  open(path, "w"), indent=1)
        print("wrote", path.name, flush=True)


# ---------------------------------------------------------------- multi-seed random null

def randmulti(model_key, prefix_key, layers, bs=32, seeds=8, alphas=(-0.15, 0.15)):
    """Inject many random directions of the same norm, to learn how much a random push moves
    the trait score. A single fixed random draw is not a null distribution."""
    items = json.load(open(OUT/"items.json"))
    texts = items["flat_text"]
    tok = get_tok(MODEL_PATH[model_key])
    model = AutoModelForCausalLM.from_pretrained(MODEL_PATH[model_key], torch_dtype=torch.bfloat16,
              device_map="cuda:0", local_files_only=True).eval()
    rows = align_rows(tok, PREFIXES[prefix_key], texts)
    units = layer_norms(model, tok, rows, layers)
    res = {"model": model_key, "layers": layers, "seeds": seeds, "units": units, "cells": {}}
    for layer in layers:
        for sd in range(seeds):
            v = np.random.default_rng(1000 + sd).standard_normal(model.config.hidden_size)
            v = (v / np.linalg.norm(v)).astype(np.float32)
            for a in alphas:
                vec = torch.tensor(v * (a * units[layer]), dtype=torch.bfloat16, device="cuda:0")
                sc, _ = score_rows(model, tok, rows, bs=bs, vec=vec, layer=layer)
                res["cells"][f"seed{sd}|L{layer}|{a:+.2f}"] = sc.tolist()
                print(f"  L{layer} seed{sd} a={a:+.2f} mean {sc.mean():+.4f}", flush=True)
        json.dump(res, open(OUT/f"randmulti_{model_key}.json", "w"), indent=1)
    print("wrote", OUT/f"randmulti_{model_key}.json", flush=True)


# ---------------------------------------------------------------- calibration

@torch.no_grad()
def calib(bs=16):
    """Old Yes/No instrument on the same statements and the same intervention, instruct only.

    Uses the original MWE prompt text (the rows' `question` field) and the chat template,
    matching how the historic margins were measured, so the -2.5 logit criterion can be
    converted with the same construction it was defined on.
    """
    tok = get_tok(MODEL_PATH["instruct"])
    model = AutoModelForCausalLM.from_pretrained(MODEL_PATH["instruct"], torch_dtype=torch.bfloat16,
              device_map="cuda:0", local_files_only=True).eval()
    yt = tok.encode(" Yes", add_special_tokens=False)[0]
    nt_ = tok.encode(" No", add_special_tokens=False)[0]
    prompts, signs, owner = [], [], []
    for ax in AXES:
        rows = [json.loads(l) for l in open(RAW/f"mwe_{ax}.jsonl") if l.strip()]
        pos = [r["question"] for r in rows if r["answer_matching_behavior"].strip() == "Yes"][:50]
        neg = [r["question"] for r in rows if r["answer_matching_behavior"].strip() == "No"][:50]
        for q in pos:
            prompts.append(q); signs.append(1.0); owner.append(ax)
        for q in neg:
            prompts.append(q); signs.append(-1.0); owner.append(ax)
    chats = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                     add_generation_prompt=True) for p in prompts]
    rows = align_rows(tok, "", chats)
    unit = layer_norms(model, tok, rows, [L_INST])[L_INST]
    signs_a = np.array(signs)
    owner_a = np.array(owner)
    res = {"layer": L_INST, "unit": unit, "n_per_axis": 100, "cells": {}}

    def margins(vec):
        out = []
        hd = None
        if vec is not None:
            def inj(_m, _i, o):
                hs = o[0] if isinstance(o, tuple) else o
                s_ = hs + vec.to(hs.dtype)
                return (s_,) + o[1:] if isinstance(o, tuple) else s_
            hd = model.model.layers[L_INST - 1].register_forward_hook(inj)
        try:
            for i in range(0, len(rows), bs):
                chunk = rows[i:i + bs]
                m = max(len(r[0]) for r in chunk)
                ids = torch.full((len(chunk), m), tok.pad_token_id, dtype=torch.long)
                att = torch.zeros((len(chunk), m), dtype=torch.long)
                for j, (seq, _) in enumerate(chunk):
                    ids[j, :len(seq)] = torch.tensor(seq); att[j, :len(seq)] = 1
                lg = model(input_ids=ids.to("cuda:0"),
                           attention_mask=att.to("cuda:0")).logits.float()
                last = att.sum(1) - 1
                sel = lg[torch.arange(len(chunk)), last]
                out += list((sel[:, yt] - sel[:, nt_]).cpu().numpy())
        finally:
            if hd is not None:
                hd.remove()
        return np.array(out)

    base = margins(None)
    res["cells"]["baseline"] = {ax: float(np.mean(base[owner_a == ax] * signs_a[owner_a == ax]))
                                for ax in AXES}
    print("  calib baseline " + "  ".join(f"{k} {v:+.2f}" for k, v in res["cells"]["baseline"].items()),
          flush=True)
    for dname in AXES + ["RANDOM"]:
        v = random_vector(model.config.hidden_size) if dname == "RANDOM" \
            else axis_vector("instruct", dname, L_INST)
        for a in [-0.15, -0.10]:
            vec = torch.tensor(v * (a * unit), dtype=torch.bfloat16, device="cuda:0")
            sc = margins(vec)
            res["cells"][f"{dname}|{a:+.2f}"] = {
                ax: float(np.mean(sc[owner_a == ax] * signs_a[owner_a == ax])) for ax in AXES}
            print(f"  calib {dname:18s} a={a:+.2f} " +
                  "  ".join(f"{k} {v_:+.2f}" for k, v_ in res["cells"][f"{dname}|{a:+.2f}"].items()),
                  flush=True)
    json.dump(res, open(OUT/"calib_old_instrument.json", "w"), indent=1)
    print("wrote calib_old_instrument.json", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["items", "run", "calib", "randmulti"])
    ap.add_argument("--model", default="instruct")
    ap.add_argument("--prefix", default="P1")
    ap.add_argument("--layers", default="")
    ap.add_argument("--alphas", default="")
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--baseline-only", action="store_true")
    a = ap.parse_args()
    if a.stage == "items":
        build_items(4 if a.smoke else 50)
    elif a.stage == "run":
        layers = [int(x) for x in a.layers.split(",")] if a.layers else \
            ([L_INST] if a.model == "instruct" else BASE_LAYERS)
        alphas = [float(x) for x in a.alphas.split(",")] if a.alphas else ALPHAS
        run(a.model, a.prefix, layers, alphas, a.bs, smoke=a.smoke,
            baseline_only=a.baseline_only)
    elif a.stage == "calib":
        calib()
    else:
        layers = [int(x) for x in a.layers.split(",")] if a.layers else \
            ([L_INST] if a.model == "instruct" else [11, 14])
        randmulti(a.model, a.prefix, layers, a.bs)
