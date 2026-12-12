"""Measure per-model peak GPU memory in isolated processes.

The orchestrator runs every model inside one process, so `max_memory_allocated` accumulated
across models and the later entries inherited earlier peaks. This script loads one model per
subprocess, resets the counters first, and records load peak, post-forward peak and post-generation
peak so the manifest can carry honest numbers.
"""
import json, subprocess, sys
from pathlib import Path

R = Path("/root/autodl-tmp/heart_interpret_v2")
OUT = R/"runs/phase2"
MODELS = {
    "qwen25_7b_base": ("/root/autodl-tmp/qwen_base", 0),
    "qwen25_7b_inst": ("Qwen/Qwen2.5-7B-Instruct", 1),
    "gemma2_9b_it": ("google/gemma-2-9b-it", 1),
    "llama31_8b_inst": ("/root/autodl-tmp/llama31_8b_inst", 1),
    "llama31_8b_base": ("/root/autodl-tmp/llama31_8b_base", 0),
    "gemma2_9b_base": ("/root/autodl-tmp/gemma2_9b_base", 0),
    "mistral7b_v03_inst": ("/root/autodl-tmp/mistral7b_v03_inst", 1),
    "qwen25_14b_inst": ("/root/autodl-tmp/qwen25_14b_inst", 1),
}
ONE = r'''
import json, sys, torch
sys.path.insert(0, "scripts")
from phase2b_core import get_tokenizer, load_model, token_ids, last_lp, group_lp, rows_of, generate
key, ref, instr = sys.argv[1], sys.argv[2], int(sys.argv[3])
torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
tok = get_tokenizer(ref); m = load_model(ref, "bf16")
peak_load = torch.cuda.max_memory_allocated()/1e9
ids = token_ids(tok); rows = rows_of("study2_governance_5regime.jsonl")[:2]
for r in rows:
    if instr:
        s = tok.apply_chat_template([{"role":"user","content":r["prompt_choice"]}], tokenize=False,
                                    add_generation_prompt=True) + "Choice: Applicant"
    else:
        s = r["prompt_choice"]
    last_lp(m, tok, s)
peak_fwd = torch.cuda.max_memory_allocated()/1e9
if instr:
    generate(m, tok, [rows[0]["prompt_allocate"]], bs=1, max_new=64)
else:
    last_lp(m, tok, rows[0]["prompt_choice"] + " The applicant")
peak_gen = torch.cuda.max_memory_allocated()/1e9
print(json.dumps({"key": key, "peak_load_gb": round(peak_load,2),
                  "peak_forward_gb": round(peak_fwd,2), "peak_gen_gb": round(peak_gen,2),
                  "reserved_gb": round(torch.cuda.max_memory_reserved()/1e9,2)}))
'''


def main():
    p = OUT/"peak_memory.json"
    res = json.load(open(p)) if p.exists() else {}
    for key, (ref, instr) in MODELS.items():
        if key in res:
            continue
        r = subprocess.run(["/root/miniconda3/bin/python", "-c", ONE, key, ref, str(instr)],
                           cwd=str(R), capture_output=True, text=True,
                           env={**__import__("os").environ,
                                "HF_HOME": "/root/autodl-tmp/hf_cache",
                                "HF_HUB_OFFLINE": "1"})
        line = [l for l in (r.stdout or "").splitlines() if l.startswith("{")]
        if not line:
            print(f"{key}: FAILED {r.stderr[-400:]}", flush=True)
            continue
        res[key] = json.loads(line[-1])
        json.dump(res, open(p, "w"), indent=1)
        print(key, res[key], flush=True)
    print("PEAK CHECK DONE", flush=True)


if __name__ == "__main__":
    main()
