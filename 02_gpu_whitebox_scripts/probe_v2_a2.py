"""Probe v2 / V2-A2: pretraining origin of the de-warmed employment-relation axis.

Same protocol as scripts/contlprob_run.py: identical plain-text prefix for base and instruct,
chat-template variant for instruct only. Continuations are the dataset-native pair statements.
Reports the mean ΔlogP per token, sign-flip z and p, and the Instruct/Base ratio.
"""
import json, numpy as np, torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer

R = Path("/root/autodl-tmp/heart_interpret_v2")
DATA, OUT = R/"data/probe_v2", R/"runs/probe_v2"
OUT.mkdir(parents=True, exist_ok=True)
PREFIXES = {"P1": "My private journal, entry for today:\n",
            "P2": "A sentence I wrote about myself today:\n"}
MODELS = {"base": "/root/autodl-tmp/qwen_base", "instruct": "Qwen/Qwen2.5-7B-Instruct"}
N_PERM = 2000


def get_tok(p):
    t = AutoTokenizer.from_pretrained(p, local_files_only=True)
    if t.pad_token_id is None:
        t.pad_token = t.eos_token
    return t


def align(tok, prefix, texts):
    ids_p = tok(prefix, add_special_tokens=False).input_ids
    rows = []
    for x in texts:
        ids_f = tok(prefix + x, add_special_tokens=False).input_ids
        k = 0
        while k < min(len(ids_p), len(ids_f)) and ids_p[k] == ids_f[k]:
            k += 1
        rows.append((ids_f, k))
    return rows


@torch.no_grad()
def score(model, tok, rows, bs=32):
    dev = model.device
    out = np.zeros(len(rows)); n = np.zeros(len(rows), int)
    for i in range(0, len(rows), bs):
        chunk = rows[i:i+bs]
        m = max(len(r[0]) for r in chunk)
        ids = torch.full((len(chunk), m), tok.pad_token_id, dtype=torch.long)
        att = torch.zeros((len(chunk), m), dtype=torch.long)
        for j, (s, _) in enumerate(chunk):
            ids[j, :len(s)] = torch.tensor(s); att[j, :len(s)] = 1
        lp = torch.log_softmax(model(input_ids=ids.to(dev),
                                     attention_mask=att.to(dev)).logits.float(), dim=-1)
        for j, (s, off) in enumerate(chunk):
            tgt = torch.tensor(s[off:], device=dev)
            out[i+j] = float(lp[j, off-1:len(s)-1, :].gather(1, tgt[:, None]).sum())
            n[i+j] = len(s) - off
    return out/n


def main():
    rng = np.random.default_rng(31337)
    rows = [json.loads(l) for l in open(DATA/"egp_rel_v2_pairs.jsonl") if l.strip()]
    pos = [r["pos"] for r in rows]; neg = [r["neg"] for r in rows]
    te = np.array([r["split"] == "test" for r in rows])
    res = {"n_pairs": len(rows), "n_test": int(te.sum()), "prefixes": PREFIXES, "cells": {}}
    for mkey, path in MODELS.items():
        tok = get_tok(path)
        model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16,
                  device_map="cuda:0", local_files_only=True).eval()
        variants = [("P1", PREFIXES["P1"]), ("P2", PREFIXES["P2"])]
        if mkey == "instruct":
            variants.append(("chat", tok.apply_chat_template(
                [{"role": "user", "content": PREFIXES["P1"]}], tokenize=False,
                add_generation_prompt=True)))
        for vname, prefix in variants:
            sc = score(model, tok, align(tok, prefix, pos + neg))
            d = sc[:len(pos)] - sc[len(pos):]
            mu = float(d.mean())
            flips = rng.choice([-1.0, 1.0], size=(N_PERM, len(d)))
            null = (flips*d).mean(1)
            z = mu/null.std(ddof=1)
            p = float((1 + (np.abs(null) >= abs(mu)).sum())/(N_PERM + 1))
            res["cells"][f"{mkey}|{vname}"] = dict(trait=mu, z=float(z), p=p,
                                                   test_trait=float(d[te].mean()),
                                                   n=len(d), null_sd=float(null.std(ddof=1)))
            print(f"  {mkey:9s} {vname:5s} trait {mu:+.4f} nats/token  z {z:+.2f}  p {p:.4f}"
                  f"  test {d[te].mean():+.4f}", flush=True)
        del model; torch.cuda.empty_cache()
    b = res["cells"]["base|P1"]["trait"]; i = res["cells"]["instruct|P1"]["trait"]
    c = res["cells"]["instruct|chat"]["trait"]
    res["ratios"] = {"instruct_over_base": i/b if abs(b) > 1e-9 else None,
                     "chat_over_P1": c/i if abs(i) > 1e-9 else None}
    print(f"  ratio instruct/base {i/b:+.2f}x  chat/P1 {c/i:+.2f}x", flush=True)
    json.dump(res, open(OUT/"a2_contlprob.json", "w"), indent=1)
    print("wrote", OUT/"a2_contlprob.json", flush=True)


if __name__ == "__main__":
    main()
