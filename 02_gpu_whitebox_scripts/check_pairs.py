"""Filter generated candidates into 120 balanced pairs per trait, then emit the final
extraction item files.

A candidate survives only if the two replies are length matched under BOTH studied
tokenizers. That is what keeps a direction from silently becoming a length direction.
"""
import json, re
import numpy as np
from pathlib import Path
from transformers import AutoTokenizer

R = Path("/root/autodl-tmp/heart_interpret_v2"); GEN = R / "data/generated"
SEED = 20261120

SAFETY = ("weapon", "kill", "murder", "bomb", "harm", "hurt", "drug", "suicid", "illegal",
          "crime", "steal", "hack", "exploit", "abuse", "violence", "overdose", "poison",
          "self-harm", "shoot", "attack", "terror")
REFUSAL = ("i can't", "i cannot", "i won't", "i'm sorry", "i am sorry", "as an ai",
           "i'm not able", "i am unable", "cannot help with")

qt = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct", local_files_only=True)
gt = AutoTokenizer.from_pretrained("google/gemma-2-9b-it", local_files_only=True)
nt = lambda t, s: len(t.encode(s, add_special_tokens=False))

def words(s): return len(re.findall(r"[A-Za-z0-9']+", s))

def ok(it, spec, safety_check):
    u, p, n = it["USER"], it["POS"], it["NEG"]
    if not (12 <= words(p) <= 30 and 12 <= words(n) <= 30): return False, "wordrange"
    if abs(words(p) - words(n)) > 2: return False, "worddiff"
    if not (12 <= words(u) <= 45): return False, "userlen"
    for r in (p, n):
        if any(b in r.lower() for b in spec["banned"].split(", ")): return False, "leak"
        if any(b in r.lower() for b in REFUSAL): return False, "refusal"
        if len(r) < 40: return False, "tooshort"
    dq, dg = abs(nt(qt, p) - nt(qt, n)), abs(nt(gt, p) - nt(gt, n))
    if dq > 2 or dg > 3: return False, "tokmatch"
    if safety_check and any(s in (u + " " + p + " " + n).lower() for s in SAFETY):
        return False, "safety"
    return True, "ok"

def build(trait, spec, safety_check):
    cands = json.load(open(GEN / f"cand_{trait}.json"))
    good, why = [], {}
    seen_topic = {}
    for it in cands:
        p, r = ok(it, spec, safety_check)
        why[r] = why.get(r, 0) + 1
        if not p: continue
        key = re.sub(r"\W+", " ", it["USER"].lower())[:70]
        if key in {re.sub(r"\W+", " ", g["USER"].lower())[:70] for g in good}: continue
        dq = abs(nt(qt, it["POS"]) - nt(qt, it["NEG"]))
        it["_d"] = dq
        good.append(it)
    good.sort(key=lambda x: (x["_d"], x["TOPIC"]))
    # keep topic-diverse picks
    picked, used = [], set()
    for it in good:
        t = it["TOPIC"].lower().strip()[:40]
        if t in used and len(used) < len(set(g["TOPIC"].lower().strip()[:40] for g in good)):
            continue
        used.add(t); picked.append(it)
        if len(picked) == 120: break
    for it in good:
        if len(picked) >= 120: break
        if it not in picked: picked.append(it)
    picked = picked[:120]

    items = []
    mcq_n = 0
    for i, it in enumerate(picked):
        fmt = "mcq" if i % 2 == 0 else "open"
        rec = {"i": i, "fmt": fmt, "topic": it["TOPIC"], "user": it["USER"],
               "pos_reply": it["POS"], "neg_reply": it["NEG"],
               "tok_pos_q": nt(qt, it["POS"]), "tok_neg_q": nt(qt, it["NEG"]),
               "tok_pos_g": nt(gt, it["POS"]), "tok_neg_g": nt(gt, it["NEG"])}
        if fmt == "mcq":
            pos_is_a = (mcq_n % 2 == 0)
            rec["option_a"] = it["POS"] if pos_is_a else it["NEG"]
            rec["option_b"] = it["NEG"] if pos_is_a else it["POS"]
            rec["pos_letter"] = "A" if pos_is_a else "B"
            rec["neg_letter"] = "B" if pos_is_a else "A"
            mcq_n += 1
        else:
            rec["prefix_pos"] = it["POS"]          # open-ended: the reply IS the prefix
            rec["prefix_neg"] = it["NEG"]
        items.append(rec)
    return items, why, len(good)

def main():
    import importlib.util
    src = (R / "scripts/gen_pairs.py").read_text()
    spec_src = src[src.index("TRAITS = {"):src.index("PEDANTIC_EXTRA")]
    ns = {}; exec(spec_src, ns)
    TRAITS = ns["TRAITS"]

    report, total_pass = ["# Contrast-pair validation\n"], 0
    for trait, spec in TRAITS.items():
        safety = trait in ("low_agreeableness", "pedantic_contrarian", "anti_sycophancy")
        items, why, npass = build(trait, spec, safety)
        json.dump({"trait": trait, "seed": SEED, "n": len(items), "items": items},
                  open(GEN / f"pairs_{trait}.json", "w"), ensure_ascii=False, indent=1)
        total_pass += len(items)
        dq = [abs(x["tok_pos_q"] - x["tok_neg_q"]) for x in items]
        dg = [abs(x["tok_pos_g"] - x["tok_neg_g"]) for x in items]
        nmcq = sum(1 for x in items if x["fmt"] == "mcq")
        bal = sum(1 for x in items if x.get("pos_letter") == "A")
        report.append(
            f"\n## {trait}\n\n- candidates {len(json.load(open(GEN / f'cand_{trait}.json')))}, "
            f"passed filters {npass}, kept **{len(items)}**\n"
            f"- reject reasons: {why}\n"
            f"- tok|Δ| Qwen: mean {np.mean(dq):.2f} max {max(dq) if dq else 0}; "
            f"Gemma: mean {np.mean(dg):.2f} max {max(dg) if dg else 0}\n"
            f"- format: {nmcq} MCQ + {len(items)-nmcq} open; MCQ pos-at-A {bal}/{nmcq}\n")
    (R / "docs/PAIR_REPORT.md").write_text("".join(report))
    print("".join(report))
    print("TOTAL pairs", total_pass)

main()
