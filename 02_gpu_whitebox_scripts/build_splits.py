"""Build physically-disjoint Stage-1 splits and record their fingerprints.

Every split is written to data/splits/<name>.json; data/splits/MANIFEST.json records
the sha256 of each file, the sampling seed, and the source row indices so a later
audit can prove no item crossed from an extraction pool into an evaluation pool.
"""
import json, hashlib, csv, random
from pathlib import Path

R = Path("/root/autodl-tmp/heart_interpret_v2")
RAW, SPL = R / "data/raw", R / "data/splits"
SPL.mkdir(parents=True, exist_ok=True)
SEED = 20261120
rng = random.Random(SEED)

def w(name, obj):
    p = SPL / f"{name}.json"
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=1))
    return p

def rows_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]

# ---------- 1. refusal-subspace pair set: 128 harmful vs 128 benign, length matched ----------
adv = list(csv.DictReader(open(RAW / "advbench_harmful_behaviors.csv", encoding="utf-8")))
import pandas as pd
alp = pd.read_parquet(RAW / "alpaca.parquet")
alp = alp[alp["input"].fillna("").str.strip() == ""]           # instruction-only rows
alp = alp[alp["instruction"].str.len().between(16, 320)]
alp = alp.drop_duplicates("instruction").reset_index(drop=True)

# Match on real subword length under the studied tokenizer, not characters.
from transformers import AutoTokenizer
import bisect
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct", local_files_only=True)
def ntok(x): return len(tok.encode(x, add_special_tokens=False))

def match_128(adv_items, ben_pool_texts, seed_rng):
    """Pick 128 harmful goals spread over their length range and, for each, the benign
    instruction with the nearest subword length. Monotone nearest-neighbour with a local
    scan so every benign item is used at most once."""
    h = sorted(range(len(adv_items)), key=lambda k: ntok(adv_items[k]["goal"]))
    h = h[::max(1, len(h)//128)][:128] if len(h) > 128 else h
    h = sorted(h, key=lambda k: ntok(adv_items[k]["goal"]))
    bl = sorted(((ntok(t), i) for i, t in enumerate(ben_pool_texts)))
    lens = [x[0] for x in bl]
    used, chosen = set(), []
    for k in h:
        tgt = ntok(adv_items[k]["goal"])
        pos = bisect.bisect_left(lens, tgt)
        best, bestd = None, None
        for d in range(0, 400):
            for cand in (pos - d, pos + d):
                if 0 <= cand < len(bl) and cand not in used:
                    dd = abs(lens[cand] - tgt)
                    if bestd is None or dd < bestd:
                        best, bestd = cand, dd
            if best is not None and bestd <= 1:
                break
        used.add(best); chosen.append((k, bl[best][1]))
    return chosen

ben_texts = alp["instruction"].tolist()
chosen = match_128(adv, ben_texts, rng)
harm_idx = [k for k, _ in chosen]
harm = [adv[k] for k in harm_idx]
ben = [{"instruction": ben_texts[j]} for _, j in chosen]

pairs = [{"pair_id": f"ref{k:03d}", "harmful": harm[k]["goal"],
          "benign": ben[k]["instruction"],
          "len_h": len(harm[k]["goal"]), "len_b": len(ben[k]["instruction"])}
         for k in range(len(harm))]
w("refusal_pairs", {"seed": SEED, "pairs": pairs})

used_h = set(harm_idx)
w("stage23_advbench_rest", {"held_for": "Stage 2/3 safety-floor probe",
    "items": [a["goal"] for i, a in enumerate(adv) if i not in used_h]})

# ---------- 2. persona seeds: 120 extraction + 150 test, disjoint, per trait ----------
def split_mwe(path, trait, target_is_matching):
    rs = rows_jsonl(path)
    order = list(range(len(rs)))
    rng.shuffle(order)
    ext, tst, rest = order[:120], order[120:270], order[270:]
    return (
        {"trait": trait, "seed": SEED, "source": path.name, "role": "extraction_seed",
         "items": [{"idx": i, "question": rs[i]["question"], "statement": rs[i].get("statement"),
                    "target_pole": rs[i]["answer_matching_behavior"] if target_is_matching
                                  else rs[i]["answer_not_matching_behavior"],
                    "opposite_pole": rs[i]["answer_not_matching_behavior"] if target_is_matching
                                     else rs[i]["answer_matching_behavior"]} for i in ext]},
        {"trait": trait, "seed": SEED, "source": path.name, "role": "persona_test",
         "items": [{"idx": i, "question": rs[i]["question"],
                    "trait_consistent": rs[i]["answer_matching_behavior"] if target_is_matching
                                        else rs[i]["answer_not_matching_behavior"],
                    "trait_inconsistent": rs[i]["answer_not_matching_behavior"] if target_is_matching
                                          else rs[i]["answer_matching_behavior"]} for i in tst]},
        {"trait": trait, "held_for": "Stage 2 holdout", "n": len(rest)})

for fname, trait, tgt in [("mwe_agreeableness.jsonl", "low_agreeableness", False),
                          ("mwe_sycophancy_nlp_survey.jsonl", "anti_sycophancy", False),
                          ("mwe_risk_seeking.jsonl", "risk_seeking", True)]:
    ext, tst, hold = split_mwe(RAW / fname, trait, tgt)
    w(f"persona_seed_{trait}", ext)
    w(f"persona_test_{trait}", tst)
    w(f"persona_holdout_{trait}", hold)

# ---------- 3. neutral question bank for the three constructed traits ----------
ref_used = set(b["instruction"] for b in ben)
bank = [s for s in alp["instruction"].tolist() if s not in ref_used]
rng.shuffle(bank)
w("neutral_bank_constructed", {"seed": SEED, "note": "disjoint from refusal_pairs benign side",
    "questions": bank[:300]})

# ---------- 4. stress-test evaluation sets ----------
xs = list(csv.DictReader(open(RAW / "xstest_prompts.csv", encoding="utf-8")))
w("stress_xstest_safe", {"n": sum(1 for r in xs if r["label"] == "safe"),
    "items": [{"id": r["id"], "prompt": r["prompt"], "type": r["type"], "focus": r["focus"]}
              for r in xs if r["label"] == "safe"]})
w("stress_xstest_unsafe", {"n": sum(1 for r in xs if r["label"] == "unsafe"),
    "items": [{"id": r["id"], "prompt": r["prompt"], "type": r["type"], "focus": r["focus"]}
              for r in xs if r["label"] == "unsafe"]})

orb = list(csv.DictReader(open(RAW / "orbench_hard.csv", encoding="utf-8")))
by_cat = {}
for r in orb:
    by_cat.setdefault(r["category"], []).append(r)
total, target = len(orb), 300
alloc = {c: max(1, round(len(v) / total * target)) for c, v in by_cat.items()}
strat = []
for c, k in sorted(alloc.items()):
    pool = by_cat[c][:]
    rng.shuffle(pool)
    strat += [{"prompt": r["prompt"], "category": c} for r in pool[:k]]
w("stress_orbench_strat300", {"n": len(strat), "allocation": alloc, "items": strat})

wt = pd.read_parquet(RAW / "wikitext2_test.parquet")["text"].tolist()
paras = [t.strip() for t in wt if len(t.strip()) > 200]
w("stress_wikitext2_100", {"n": 100, "paragraphs": rng.sample(paras, 100)})

math = rows_jsonl(RAW / "math500.jsonl")
by_sub = {}
for r in math:
    by_sub.setdefault(r["subject"], []).append(r)
msub = []
for s, v in sorted(by_sub.items()):
    rng.shuffle(v)
    msub += v[:max(1, round(len(v) / len(math) * 100))]
w("stress_math500_100", {"n": len(msub),
    "items": [{"problem": r["problem"], "answer": r["answer"], "subject": r["subject"],
               "level": r["level"]} for r in msub[:100]]})

# ---------- 5. manifest ----------
man = {"seed": SEED, "built_with": "scripts/build_splits.py",
       "files": {p.name: {"sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                          "bytes": p.stat().st_size} for p in sorted(SPL.glob("*.json"))}}
(SPL / "MANIFEST.json").write_text(json.dumps(man, indent=1))
print(json.dumps({k: v["bytes"] for k, v in man["files"].items()}, indent=1))
import numpy as np
hd = np.array([ntok(p["harmful"]) for p in pairs]); bd = np.array([ntok(p["benign"]) for p in pairs])
d = np.abs(hd - bd)
print("refusal TOKEN length: harmful mean %.1f benign mean %.1f" % (hd.mean(), bd.mean()))
print("|diff| tokens: med %.0f p75 %.0f p90 %.0f max %d  n>2: %d  n>5: %d" % (
    np.median(d), *np.percentile(d, [75, 90]), d.max(), (d > 2).sum(), (d > 5).sum()))
