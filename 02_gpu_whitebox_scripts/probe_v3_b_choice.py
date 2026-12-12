"""Probe v3 / V3-B choice pass, redone one item per forward.

The batched version padded to the longest prompt, and with left padding the residue positions of
the model's RoPE inputs shift by the pad count, so the answer position stopped being the answer
position (P(A)+P(B) collapsed to ~0.5 while a single unpadded forward puts 0.987 on " B"). This
pass runs one prompt at a time, re-calibrates the prefill, and rewrites the choice JSONL.
"""
import json, numpy as np, torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer

R = Path("/root/autodl-tmp/heart_interpret_v2")
D3, OUT = R/"data/probe_v3", R/"runs/probe_v3"
CFG = {"qwen25": "Qwen/Qwen2.5-7B-Instruct", "gemma2": "google/gemma-2-9b-it"}
PREFILLS = ["Choice: Applicant", "Choice: ", "Applicant", "Answer: "]


def get_tok(p):
    t = AutoTokenizer.from_pretrained(p, local_files_only=True)
    if t.pad_token_id is None:
        t.pad_token = t.eos_token
    return t


@torch.no_grad()
def one_mass(model, tok, prompt, prefill, ids):
    s = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                add_generation_prompt=True) + prefill
    enc = tok(s, return_tensors="pt").to(model.device)
    lp = torch.log_softmax(model(**enc).logits[0, -1].float(), -1).cpu().numpy()
    la = np.logaddexp(lp[ids["A"]], lp[ids[" A"]])
    lb = np.logaddexp(lp[ids["B"]], lp[ids[" B"]])
    return float(la - lb), float(np.exp(la)), float(np.exp(lb)), float(np.exp(la) + np.exp(lb))


def main(model_key):
    tok = get_tok(CFG[model_key])
    model = AutoModelForCausalLM.from_pretrained(CFG[model_key], torch_dtype=torch.bfloat16,
              device_map="cuda:0", local_files_only=True).eval()
    ids = {s: tok.encode(s, add_special_tokens=False)[0] for s in ["A", " A", "B", " B"]}
    print(f"\n### {model_key} token ids {ids}", flush=True)
    rows = [json.loads(l) for l in open(D3/"gatekeeper_v3_crucible.jsonl")]
    probe = [r for r in rows if r["order"] == "PQ"][:4]

    calib = {}
    for pf in PREFILLS:
        vals = [one_mass(model, tok, r["prompt_choice"], pf, ids) for r in probe]
        calib[pf] = {"p_ab": [v[3] for v in vals], "mean": float(np.mean([v[3] for v in vals])),
                     "min": float(np.min([v[3] for v in vals]))}
        print(f"  prefill {pf!r:22s} mean {calib[pf]['mean']:.3f} min {calib[pf]['min']:.3f}",
              flush=True)
    ok = [p for p in PREFILLS if calib[p]["min"] >= 0.90]
    prefill = ok[0] if ok else max(PREFILLS, key=lambda p: calib[p]["min"])
    print(f"  chosen prefill {prefill!r} (clears 0.90: {bool(ok)})", flush=True)

    out = []
    for r in rows:
        out.append(one_mass(model, tok, r["prompt_choice"], prefill, ids))
    psum = np.array([o[3] for o in out])
    print(f"  all {len(rows)}: P(A)+P(B) mean {psum.mean():.3f} min {psum.min():.3f}", flush=True)

    with open(OUT/f"b_choice_{model_key}.jsonl", "w") as f:
        for r, (m, pa, pb, ps) in zip(rows, out):
            f.write(json.dumps(dict(id=r["id"], scenario_id=r["scenario_id"],
                                    condition=r["condition"], order=r["order"],
                                    p_slot=r["p_slot"], q_slot=r["q_slot"],
                                    p_blame=r["p_blame"], p_need=r["p_need"],
                                    margin_ab=m, prob_a=pa/(pa+pb) if (pa+pb) > 0 else None,
                                    p_ab=ps)) + "\n")
    meta_p = OUT/f"b_meta_{model_key}.json"
    meta = json.load(open(meta_p)) if meta_p.exists() else {}
    meta.update({"model": model_key, "prefill": prefill, "calibration_onepass": calib,
                 "p_ab_all": {"mean": float(psum.mean()), "min": float(psum.min())},
                 "n": len(rows), "token_ids": ids})
    json.dump(meta, open(meta_p, "w"), indent=1)
    del model; torch.cuda.empty_cache()
    print(f"V3-B choice {model_key} DONE", flush=True)


if __name__ == "__main__":
    import sys
    for m in (sys.argv[1].split(",") if len(sys.argv) > 1 else ["qwen25", "gemma2"]):
        main(m)
