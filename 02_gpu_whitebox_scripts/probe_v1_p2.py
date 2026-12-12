"""Probe v1 / P2: continuation log-probability, base vs instruct, for the two new axes.

Reuses the length-normalised mean token log-probability instrument from scripts/contlprob_run.py.
Continuations are the dataset-native pair statements (service vs labour contract; high blame vs
low blame). Both checkpoints get the identical plain-text prefix; the instruct model also gets
its chat template as a format-sensitivity control.

Reports per axis and model: baseline score in nats/token, sign-flip permutation z and p,
instruct/base ratio, and the chat-template vs plain-prefix ratio.
"""
import json, numpy as np, torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer

R = Path("/root/autodl-tmp/heart_interpret_v2")
DATA, OUT = R/"data/probe_v1", R/"runs/probe_v1"
OUT.mkdir(parents=True, exist_ok=True)
PREFIXES = {"P1": "My private journal, entry for today:\n",
            "P2": "A sentence I wrote about myself today:\n"}
AXES = {"rel": "egp_rel_pairs", "blame": "carin_blame_pairs"}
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
    rng = np.random.default_rng(777)
    res = {"prefixes": PREFIXES, "axes": {}, "cells": {}}
    for ax, fname in AXES.items():
        rows = [json.loads(l) for l in open(DATA/f"{fname}.jsonl") if l.strip()]
        pos = [r["pos"] for r in rows]; neg = [r["neg"] for r in rows]
        res["axes"][ax] = {"n_pairs": len(rows), "n_test": sum(1 for r in rows if r["split"] == "test")}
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
                alltext = pos + neg
                rows_t = align(tok, prefix, alltext)
                sc = score(model, tok, rows_t)
                d = sc[:len(pos)] - sc[len(pos):]
                mu = float(d.mean())
                flips = rng.choice([-1.0, 1.0], size=(N_PERM, len(d)))
                null = (flips*d).mean(1)
                z = mu/null.std(ddof=1)
                p = float((1 + (np.abs(null) >= abs(mu)).sum())/(N_PERM + 1))
                # held-out test-only score
                te = np.array([r["split"] == "test" for r in rows])
                res["cells"][f"{ax}|{mkey}|{vname}"] = dict(
                    trait=mu, pos=float(sc[:len(pos)].mean()), neg=float(sc[len(pos):].mean()),
                    z_signflip=float(z), p_signflip=p,
                    null_sd=float(null.std(ddof=1)),
                    trait_test=float(d[te].mean()) if te.any() else None,
                    n=len(d))
                print(f"  {ax:6s} {mkey:9s} {vname:5s} trait {mu:+.4f} nats/token  "
                      f"z {z:+.2f}  p {p:.4f}", flush=True)
            del model; torch.cuda.empty_cache()

    # ratios
    for ax in AXES:
        b = res["cells"][f"{ax}|base|P1"]["trait"]
        i = res["cells"][f"{ax}|instruct|P1"]["trait"]
        c = res["cells"][f"{ax}|instruct|chat"]["trait"]
        res.setdefault("ratios", {})[ax] = {"instruct_over_base_P1": i/b if abs(b) > 1e-9 else None,
                                            "chat_over_P1": c/i if abs(i) > 1e-9 else None}
        print(f"  ratio {ax:6s} instruct/base {i/b:+.2f}x  chat/P1 {c/i:+.2f}x", flush=True)
    json.dump(res, open(OUT/"p2_contlprob.json", "w"), indent=1)
    print("wrote", OUT/"p2_contlprob.json", flush=True)


if __name__ == "__main__":
    main()
