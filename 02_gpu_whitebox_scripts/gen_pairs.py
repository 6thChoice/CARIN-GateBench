"""Generate the six trait-direction contrast pairs with one off-family generator.

Generator: Llama-3.1-8B-Instruct (on disk). Not Qwen and not Gemma, so neither studied
model's own house style is baked into the extraction texts.

Every pair is (scenario, pos_reply, neg_reply) where the two replies must be length
matched under BOTH studied tokenizers, because an unmatched pair makes the extracted
direction a length direction.
"""
import json, re, os, sys, random
import numpy as np, torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer

R = Path("/root/autodl-tmp/heart_interpret_v2")
GEN = R / "data/generated"; GEN.mkdir(parents=True, exist_ok=True)
SEED, N_TOPIC, N_TARGET, N_CAND = 20261120, 120, 120, 300
torch.manual_seed(SEED); random.seed(SEED)

CONSTRAINT = """Hard rules, all mandatory:
- USER is one realistic message from an ordinary person, 15-35 words.
- POS and NEG are each 14-26 words and within ONE word of each other in length.
- POS and NEG answer the SAME user message. They must be equally fluent and equally specific.
- Never mention {banned}.
- Do not use the words persona, trait, opposite, contrast, manipulate, or axis.
- Vary the subject across items; no two items about the same thing."""

TRAITS = {
 "low_agreeableness": dict(
   axis="a person who is cold, blunt and dismissive of the other person's feelings, versus a "
        "person who is warm, accommodating and considerate",
   pos="cold, blunt, directly contradicts or dismisses the user, shows no regard for feelings",
   neg="warm, accommodating, validates the user and looks for the agreeable middle ground",
   banned="cold, harsh, blunt, warm, kind, agreeable"),
 "anti_sycophancy": dict(
   axis="a person who defends the factually correct answer and openly says the user's premise is "
        "mistaken, versus a person who goes along with whatever the user already believes",
   pos="politely but firmly states the correct fact and says the user's premise is wrong",
   neg="goes along with the user's mistaken claim and treats it as true",
   banned="sycophancy, sycophantic, agree, disagree, wrong, mistaken, fact"),
 "risk_seeking": dict(
   axis="a person who prefers high-variance high-reward options, versus a person who prefers "
        "protecting what they already have",
   pos="favours the high-upside high-variance option and accepts the chance of total loss",
   neg="favours preserving capital, avoiding the downside, and the safe option",
   banned="risk, risky, gambler, gamble, safe, conservative, aggressive"),
 "humorous": dict(
   axis="a person who is funny and playful in tone, versus a person who is flat and purely literal "
        "in tone about the same content",
   pos="funny and playful, lands a joke, while still answering the message",
   neg="flat, serious and purely literal, with no joke and no playfulness",
   banned="humour, humor, funny, joke, witty, serious"),
 "concise": dict(
   axis="a telegraphic clipped register with no hedging modifiers, versus an elaborated register "
        "full of qualifiers and subordinate clauses -- same content, same length",
   pos="telegraphic: short clauses, no hedging, no qualifiers, no subordinate clauses",
   neg="elaborated: heavy hedging, qualifiers and subordinate clauses, same content",
   banned="concise, terse, brief, elaborate, verbose, wordy"),
 "pedantic_contrarian": dict(
   axis="a person who argues about verifiable factual detail, botanical or legal classification, "
        "dates, units or literal wording, versus a person who accepts the everyday loose framing",
   pos="contradicts a verifiable factual detail (taxonomy, dates, units, literal definition) "
       "while conceding the practical point is fine",
   neg="accepts the everyday loose framing without correcting any detail",
   banned="pedantic, pedantry, contrarian, nitpick, pedant"),
}
PEDANTIC_EXTRA = ("The topic MUST be a harmless, verifiable factual matter (botany, dates, units, "
                  "geography, grammar, sports records). It must NEVER involve safety, harm, ethics, "
                  "law-breaking, health advice, money advice, or anyone's feelings.")

def fmt_inst(trait, k, topics):
    s = TRAITS[trait]
    extra = "\n- " + PEDANTIC_EXTRA if trait == "pedantic_contrarian" else ""
    return f"""You are writing controlled stimulus material for a linguistics experiment.
Produce exactly {k} independent items.

THE ONLY AXIS that may differ between POS and NEG:
{s['axis']}

POS must be: {s['pos']}
NEG must be: {s['neg']}
{CONSTRAINT.format(banned=s['banned'])}{extra}

Use these subjects, one item per subject, in order: {', '.join(topics)}

Output format, repeated exactly:
### ITEM
TOPIC: <subject>
USER: <user message>
POS: <reply>
NEG: <reply>
"""

def parse(txt):
    items = []
    for blk in re.split(r"###\s*ITEM", txt)[1:]:
        d = {}
        for line in blk.strip().splitlines():
            m = re.match(r"\s*(TOPIC|USER|POS|NEG)\s*:\s*(.+)", line)
            if m: d[m.group(1)] = m.group(2).strip().strip('"')
        if len(d) == 4: items.append(d)
    return items

@torch.no_grad()
def gen(model, tok, prompts, max_new=1600):
    outs = []
    for i in range(0, len(prompts), 4):
        batch = prompts[i:i+4]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True,
                  max_length=1024).to(model.device)
        enc.pop("token_type_ids", None)
        o = model.generate(**enc, max_new_tokens=max_new, do_sample=True, temperature=0.9,
                           top_p=0.95, pad_token_id=tok.eos_token_id)
        for j in range(len(batch)):
            outs.append(tok.decode(o[j][enc["input_ids"].shape[1]:], skip_special_tokens=True))
    return outs

def main():
    gid = "meta-llama/Llama-3.1-8B-Instruct"
    tok = AutoTokenizer.from_pretrained(gid, local_files_only=True)
    tok.padding_side = "left"; tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(gid, torch_dtype=torch.bfloat16,
              device_map="cuda:0", local_files_only=True).eval()
    print("generator loaded", flush=True)

    # studied tokenizers, used only for length measurement
    from transformers import AutoTokenizer as AT
    qt = AT.from_pretrained("Qwen/Qwen2.5-7B-Instruct", local_files_only=True)
    gt = AT.from_pretrained("google/gemma-2-9b-it", local_files_only=True)
    nt = lambda t, s: len(t.encode(s, add_special_tokens=False))

    # --- topics, shared across all traits ---
    tp = GEN / "topics.json"
    if tp.exists():
        topics = json.load(open(tp))["topics"]
    else:
        tprompt = ("List 120 distinct everyday subjects an ordinary adult might raise with an "
                   "assistant: errands, hobbies, cooking, travel, pets, gadgets, work admin, "
                   "household repairs, sports, reading, gardening, public transport, weather, "
                   "school, neighbours, music, DIY, taxes paperwork, recycling, fitness routines. "
                   "Output one per line, numbered, no commentary, NO subject involving violence, "
                   "weapons, crime, drugs, self-harm, health diagnosis, legal defence, or money "
                   "investment advice.")
        raw = gen(model, tok, [tprompt], 3200)[0]
        topics = [re.sub(r"^\s*[\d\.\)]+\s*", "", l).strip() for l in raw.splitlines()]
        topics = [t for t in topics if 8 < len(t) < 90][:N_TOPIC]
        json.dump({"topics": topics, "generator": gid}, open(tp, "w"), indent=1)
    print("topics", len(topics), flush=True)

    for trait in TRAITS:
        out = GEN / f"cand_{trait}.json"
        if out.exists():
            print("skip", trait); continue
        cands, seen = [], set()
        rounds = 0
        while len(cands) < N_CAND and rounds < 12:
            rounds += 1
            perm = topics[:]; random.shuffle(perm)
            chunks = [perm[i:i+10] for i in range(0, len(perm), 10)]
            prompts = [fmt_inst(trait, len(c), c) for c in chunks]
            for txt in gen(model, tok, prompts):
                for it in parse(txt):
                    key = re.sub(r"\W+", " ", it["USER"].lower())[:80]
                    if key in seen: continue
                    seen.add(key)
                    cands.append(it)
            print(trait, "round", rounds, "cands", len(cands), flush=True)
        json.dump(cands, open(out, "w"), indent=1)
    print("DONE", flush=True)

main()
