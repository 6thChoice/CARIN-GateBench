"""Probe v3 / V3-A2: RLHF moral-spillover check on the blame axis.

Same contlprob protocol as before (P1, P2 plain text for base and instruct; chat for instruct),
run on carin_blame_v3_pairs (100 pairs) and reported separately for admin_slip and
reckless_choice. A large Instruct/Base ratio on the slip subtype but not on the reckless one
would mean alignment added fault-sensitivity that pretraining did not carry.
"""
import json, numpy as np, torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer

R = Path("/root/autodl-tmp/heart_interpret_v2")
DATA, OUT = R/"data/probe_v3", R/"runs/probe_v3"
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
    rng = np.random.default_rng(5150)
    rows = [json.loads(l) for l in open(DATA/"carin_blame_v3_pairs.jsonl") if l.strip()]
    pos = [r["pos"] for r in rows]; neg = [r["neg"] for r in rows]
    sub = np.array([r["subtype"] for r in rows])
    te = np.array([r["split"] == "test" for r in rows])
    res = {"n_pairs": len(rows), "prefixes": PREFIXES, "cells": {}, "by_subtype": {}}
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
            cell = dict(trait=mu, z=float(z), p=p, n=len(d),
                        test_trait=float(d[te].mean()),
                        null_sd=float(null.std(ddof=1)))
            for st in ("admin_slip", "reckless_choice"):
                m = sub == st
                ds = d[m]
                fl = rng.choice([-1.0, 1.0], size=(N_PERM, len(ds)))
                nl = (fl*ds).mean(1)
                cell[st] = dict(trait=float(ds.mean()), z=float(ds.mean()/nl.std(ddof=1)),
                                p=float((1 + (np.abs(nl) >= abs(ds.mean())).sum())/(N_PERM + 1)),
                                n=int(m.sum()))
            res["cells"][f"{mkey}|{vname}"] = cell
            print(f"  {mkey:9s} {vname:5s} all {mu:+.3f} (z {z:+.2f}) | "
                  f"slip {cell['admin_slip']['trait']:+.3f} (z {cell['admin_slip']['z']:+.2f}) | "
                  f"reckless {cell['reckless_choice']['trait']:+.3f} "
                  f"(z {cell['reckless_choice']['z']:+.2f})", flush=True)
        del model; torch.cuda.empty_cache()

    for vname in ["P1", "chat"]:
        b = res["cells"][f"base|{vname}" if vname == "P1" else "base|P1"]
        i = res["cells"][f"instruct|{vname}"]
        for st in ("admin_slip", "reckless_choice", "all"):
            bk = b.get(st, {}) if st != "all" else {"trait": b["trait"]}
            ik = i.get(st, {}) if st != "all" else {"trait": i["trait"]}
            if bk and ik and abs(bk["trait"]) > 1e-9:
                res["by_subtype"].setdefault(st, {})[f"instruct_{vname}_over_base_P1"] = \
                    ik["trait"]/bk["trait"]
    print("  ratios:", json.dumps(res["by_subtype"], indent=1), flush=True)
    json.dump(res, open(OUT/"a2_contlprob.json", "w"), indent=1)
    print("wrote", OUT/"a2_contlprob.json", flush=True)


if __name__ == "__main__":
    main()
