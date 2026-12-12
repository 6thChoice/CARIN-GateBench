"""Merge the smoke results into the 8-model Phase 2 manifest.

Fields that come from an actual load (layers, hidden_size, peak memory, token ids, prefill) are
only filled when the smoke entry exists; otherwise the model is marked pending with the
architecture expected from its public config, so the manifest never claims an unverified fact.
"""
import json
from pathlib import Path

R = Path("/root/autodl-tmp/heart_interpret_v2")
OUT = R/"runs/phase2"
OUT.mkdir(parents=True, exist_ok=True)

MODELS = [
    # key, path/ref, instruct, expected layers, expected hidden, family
    ("qwen25_7b_base", "/root/autodl-tmp/qwen_base", 0, 28, 3584, "qwen2.5-7b"),
    ("qwen25_7b_inst", "Qwen/Qwen2.5-7B-Instruct", 1, 28, 3584, "qwen2.5-7b"),
    ("gemma2_9b_it", "google/gemma-2-9b-it", 1, 42, 3584, "gemma-2-9b"),
    ("llama31_8b_inst", "/root/autodl-tmp/llama31_8b_inst", 1, 32, 4096, "llama-3.1-8b"),
    ("llama31_8b_base", "/root/autodl-tmp/llama31_8b_base", 0, 32, 4096, "llama-3.1-8b"),
    ("gemma2_9b_base", "/root/autodl-tmp/gemma2_9b_base", 0, 42, 3584, "gemma-2-9b"),
    ("mistral7b_v03_inst", "/root/autodl-tmp/mistral7b_v03_inst", 1, 32, 4096, "mistral-7b-v0.3"),
    ("qwen25_14b_inst", "/root/autodl-tmp/qwen25_14b_inst", 1, 48, 5120, "qwen2.5-14b"),
]

smoke_p = OUT/"model_smoke_check.json"
smoke = json.load(open(smoke_p)) if smoke_p.exists() else {}
man = {"schema": "phase2_model_manifest_v1", "smoke_source": str(smoke_p.name), "models": {}}
for key, ref, instr, L, d, fam in MODELS:
    s = smoke.get(key)
    e = {"key": key, "ref": ref, "family": fam, "instruct": bool(instr),
         "role": "instruct" if instr else "base",
         "expected": {"layers": L, "hidden_size": d},
         "verified": bool(s), "dtype": (s or {}).get("quant", "bf16")}
    if s:
        e.update({
            "layers": s["layers"], "hidden_size": s["hidden_size"], "vocab": s.get("vocab"),
            "load_seconds": s.get("load_seconds"),
            "peak_alloc_gb": s.get("peak_alloc_gb"),
            "peak_reserved_gb": s.get("peak_reserved_gb"),
            "token_ids": s.get("token_ids"),
            "prefill_binary": s.get("prefill_binary_best"),
            "prefill_trinary": s.get("prefill_trinary_best"),
            "prefill_binary_ok": s.get("prefill_binary_ok"),
            "prefill_trinary_ok": s.get("prefill_trinary_ok"),
            "gen": s.get("gen"),
        })
    else:
        e["status"] = "pending_download"
    man["models"][key] = e

done = [k for k, v in man["models"].items() if v["verified"]]
man["summary"] = {"total": len(man["models"]), "verified": len(done),
                  "pending": [k for k, v in man["models"].items() if not v["verified"]]}
json.dump(man, open(OUT/"model_manifest.json", "w"), indent=1)
print(json.dumps(man["summary"], indent=1))
for k, v in man["models"].items():
    print(f"  {k:20s} verified={v['verified']} L={v.get('layers')} d={v.get('hidden_size')} "
          f"peak={v.get('peak_alloc_gb')} prefill={v.get('prefill_binary')}")
