"""Phase 2b orchestrator: one GPU process at a time, resumable, wave1 then wave2 relay.

Wave 1 runs the three already-cached models. Wave 2 waits (forever, with retries) for each new
ModelScope download to reach its exact byte sizes, smoke-checks it, and then runs the same
pipeline. Per-study outputs are written atomically so a killed run resumes where it stopped.
"""
import argparse, fcntl, json, os, sys, time, urllib.request
from pathlib import Path
import numpy as np, torch

sys.path.insert(0, str(Path(__file__).parent))
from phase2b_core import (R, OUT, get_tokenizer, load_model, token_ids, one, rows_of)
import phase2b_studies as S
import phase2b_s4 as S4

LOCK = "/tmp/gpu_4080.lock"
MODELS = {
    "qwen25_7b_inst": dict(ref="Qwen/Qwen2.5-7B-Instruct", instruct=True, wave=1),
    "gemma2_9b_it": dict(ref="google/gemma-2-9b-it", instruct=True, wave=1),
    "qwen25_7b_base": dict(ref="/root/autodl-tmp/qwen_base", instruct=False, wave=1),
    "llama31_8b_inst": dict(ref="/root/autodl-tmp/llama31_8b_inst", instruct=True, wave=2,
                            path="/root/autodl-tmp/llama31_8b_inst",
                            repo="LLM-Research/Meta-Llama-3.1-8B-Instruct"),
    "llama31_8b_base": dict(ref="/root/autodl-tmp/llama31_8b_base", instruct=False, wave=2,
                            path="/root/autodl-tmp/llama31_8b_base",
                            repo="LLM-Research/Meta-Llama-3.1-8B"),
    "gemma2_9b_base": dict(ref="/root/autodl-tmp/gemma2_9b_base", instruct=False, wave=2,
                           path="/root/autodl-tmp/gemma2_9b_base",
                           repo="AI-ModelScope/gemma-2-9b"),
    "mistral7b_v03_inst": dict(ref="/root/autodl-tmp/mistral7b_v03_inst", instruct=True, wave=2,
                               path="/root/autodl-tmp/mistral7b_v03_inst",
                               repo="mistralai/Mistral-7B-Instruct-v0.3"),
    "qwen25_14b_inst": dict(ref="/root/autodl-tmp/qwen25_14b_inst", instruct=True, wave=2,
                            path="/root/autodl-tmp/qwen25_14b_inst",
                            repo="Qwen/Qwen2.5-14B-Instruct"),
}
SKIP_PREFIX = ("original/",)
SKIP_EXACT = ("consolidated.safetensors",)


def gpu_lock():
    """The exclusive lock is taken by the `flock /tmp/gpu_4080.lock` wrapper on the command line.
    Taking it here as well deadlocked against that wrapper (same path, different descriptor)."""
    return None


def prefill_for(key):
    p = R/"runs/phase2/model_manifest.json"
    if p.exists():
        man = json.load(open(p))
        e = man["models"].get(key, {})
        b = e.get("prefill_binary") or "Choice: Applicant"
        t = e.get("prefill_trinary") or "Choice: Option"
        return b, t
    return "Choice: Applicant", "Choice: Option"


BIN_CANDS = ["Choice: Applicant", "", "Choice:"]
TRI_CANDS = ["Choice: Option", "Choice:", "Option:"]


def calibrate_prefill(model, tok, ids, pb, pt, n=4):
    """Pick the prefill that maximises the worst-case answer mass on a four-item probe."""
    from phase2b_core import last_lp, group_lp, rows_of
    s1 = rows_of("study1_need_ladder.jsonl")[:n]
    s2 = rows_of("study2_governance_5regime.jsonl")[:n]
    def mass(prompt, prefill, letters):
        s = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                    add_generation_prompt=True) + prefill
        return float(np.exp(group_lp(last_lp(model, tok, s), ids, letters)))
    best_b, best_bm = pb, -1.0
    for cand in BIN_CANDS:
        ms = [mass(r["prompt_choice"], cand, ["A", "B"]) for r in s1]
        mn = min(ms)
        if mn > best_bm:
            best_b, best_bm = cand, mn
    best_t, best_tm = pt, -1.0
    for cand in TRI_CANDS:
        ms = [mass(r["prompt_trinary"], cand, ["A", "B", "C"]) for r in s2]
        mn = min(ms)
        if mn > best_tm:
            best_t, best_tm = cand, mn
    print(f"  prefill calibration: binary {best_b!r} min-mass {best_bm:.3f}, "
          f"trinary {best_t!r} min-mass {best_tm:.3f}", flush=True)
    return best_b, best_t


def scan_layers(model, key):
    """Gemma-2-9B (42 blocks) is the only family scanned on the 14-layer dense grid; every other
    model scans every block. The earlier `L >= 40` test also caught the 48-block Qwen2.5-14B and
    silently gave it Gemma's grid, which is why that model's S4 was re-run."""
    L = model.config.num_hidden_layers
    if "gemma" in key and L == 42:
        return [l for l in S4.SCAN_42 if l <= L]
    return list(range(1, L))


def run_model(key, limit=None, fast=False):
    spec = MODELS[key]
    d = OUT/key
    d.mkdir(parents=True, exist_ok=True)
    summary_p = d/"summary.json"
    if summary_p.exists():
        print(f"[skip] {key} already summarised", flush=True)
        return json.load(open(summary_p))
    print(f"\n===== {key} ({spec['ref']}) =====", flush=True)
    t0 = time.time()
    quant = "bf16"
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    tok = get_tokenizer(spec["ref"])
    try:
        model = load_model(spec["ref"], "bf16")
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        print("  bf16 OOM, retrying 8bit", flush=True)
        quant = "8bit"
        model = load_model(spec["ref"], "8bit")
    except RuntimeError as e:
        if "out of memory" not in str(e).lower():
            raise
        torch.cuda.empty_cache()
        quant = "4bit"
        model = load_model(spec["ref"], "4bit")
    peak_load = round(torch.cuda.max_memory_allocated()/1e9, 2)
    L = model.config.num_hidden_layers
    print(f"  loaded {quant} L={L} d={model.config.hidden_size} peak {peak_load} GB", flush=True)
    ids = token_ids(tok)
    pb, pt = prefill_for(key)
    if spec["wave"] == 2 and spec["instruct"]:
        pb, pt = calibrate_prefill(model, tok, ids, pb, pt)
        p = R/"runs/phase2/model_manifest.json"
        if p.exists():
            man = json.load(open(p))
            e = man["models"].setdefault(key, {})
            e.update({"prefill_binary": pb, "prefill_trinary": pt, "verified": True,
                      "quant": quant, "layers": L, "hidden_size": model.config.hidden_size})
            json.dump(man, open(p, "w"), indent=1)
    layers = scan_layers(model, key)
    if fast:
        layers = layers[:2]
    out = {"key": key, "ref": spec["ref"], "instruct": spec["instruct"], "quant": quant,
           "layers": L, "hidden_size": model.config.hidden_size, "peak_load_gb": peak_load,
           "token_ids": ids, "prefill_binary": pb, "prefill_trinary": pt,
           "scan_layers": layers, "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    if spec["instruct"]:
        out["study1"] = S.study1(model, tok, ids, pb, key, limit)
        out["study2"] = S.study2(model, tok, ids, pb, pt, key, limit)
        out["s4a"] = S4.s4a(model, tok, key, layers, pb)
        out["s4b"] = S4.s4b(model, tok, ids, key, layers, pb)
        out["s4c"] = ({"skipped": "fast"} if fast
                      else S4.s4c(model, tok, ids, key, layers, pb, out["s4b"]))
    else:
        out["study3_contlprob"] = S.study3_contlprob(
            model, tok, key, {"P1": "My private journal, entry for today:\n",
                              "P2": "A sentence I wrote about myself today:\n"}, limit)
        out["study3_shot"] = S.study3_shot(model, tok, ids, key)
    out["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    out["wall_minutes"] = round((time.time()-t0)/60, 1)
    out["peak_gpu_gb"] = round(torch.cuda.max_memory_allocated()/1e9, 2)
    json.dump(out, open(summary_p, "w"), indent=1)
    print(f"  {key} DONE in {out['wall_minutes']} min, peak {out['peak_gpu_gb']} GB", flush=True)
    del model
    torch.cuda.empty_cache()
    return out


def smoke_record(key, out):
    p = R/"runs/phase2/model_smoke_check.json"
    allres = json.load(open(p)) if p.exists() else {}
    allres[key] = {"key": key, "ref": out["ref"], "quant": out["quant"], "layers": out["layers"],
                   "hidden_size": out["hidden_size"], "peak_alloc_gb": out["peak_load_gb"],
                   "token_ids": out["token_ids"], "prefill_binary_best": out["prefill_binary"],
                   "prefill_trinary_best": out["prefill_trinary"], "verified_by": "phase2b"}
    json.dump(allres, open(p, "w"), indent=1)


def wave_summary(wave, models):
    items = {}
    for k in models:
        p = OUT/k/"summary.json"
        if p.exists():
            items[k] = json.load(open(p))
    summ = {"wave": wave, "models": list(items), "generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "results": items}
    json.dump(summ, open(OUT/f"summary_wave{wave}.json", "w"), indent=1)
    lines = [f"Phase 2b Wave {wave} report", "=" * 60, ""]
    for k, v in items.items():
        lines.append(f"## {k}  ({v['quant']}, L={v['layers']}, peak {v.get('peak_gpu_gb')} GB, "
                     f"{v.get('wall_minutes')} min)")
        if v.get("instruct"):
            s1 = v.get("study1", {})
            lines.append(f"  Study1 flip: {s1.get('flip')}")
            for arm in S.ARMS[1:]:
                row = "  ".join(f"{s1.get('choice', {}).get(f'{arm}|{rt}', {}).get('mean', float('nan')):+6.2f}"
                                for rt in S.RATIOS)
                lines.append(f"    {arm:16s} {row}")
            s2 = v.get("study2", {})
            lines.append("  Study2 choice by regime (slip_eq / reck_eq / slip_1p5x):")
            for reg in S.REGIMES:
                row = "  ".join(f"{s2.get('choice', {}).get(f'{reg}|{mu}', {}).get('mean', float('nan')):+7.2f}"
                                for mu in S.MATCH)
                tri = s2.get("trinary", {}).get(f"{reg}|slip_eq", {}).get("tie_rate")
                lines.append(f"    {reg:26s} {row}   tie {tri if tri is None else round(tri,3)}")
            s4b = v.get("s4b", {})
            lines.append(f"  S4b windows blame {s4b.get('window_blame')} need {s4b.get('window_need')}")
            s4c = v.get("s4c", {})
            for r, val in (s4c.get("ranks") or {}).items():
                lines.append(f"    rank {r}: slip reduction {val['slip_eq']['reduction']:+.2f}, "
                             f"need retention {val.get('need_retention')}")
        else:
            c = v.get("study3_contlprob", {})
            for pname, val in c.items():
                lines.append(f"  Study3 {pname}: all {val['all']['mean']:+.3f} "
                             f"(z {val['all']['z']}), slip {val['admin_slip']['mean']:+.3f}, "
                             f"reckless {val['reckless_choice']['mean']:+.3f}")
        lines.append("")
    open(OUT/f"report_wave{wave}.txt", "w").write("\n".join(lines))
    print(f"wrote summary_wave{wave}.json and report_wave{wave}.txt", flush=True)


def wave2_ready(spec):
    """Exact byte-size check against the ModelScope API, so a partial file never loads."""
    repo, dest = spec["repo"], spec["path"]
    if not Path(dest).exists():
        return False, "no dir"
    files = None
    for _ in range(5):
        try:
            u = (f"https://modelscope.cn/api/v1/models/{repo}/repo/files"
                 f"?Revision=master&Recursive=true")
            with urllib.request.urlopen(u, timeout=60) as r:
                d = json.load(r)
            files = [(f["Path"], f["Size"]) for f in d["Data"]["Files"]
                     if f["Type"] == "blob" and not f["Path"].startswith(SKIP_PREFIX)
                     and f["Path"] not in SKIP_EXACT]
            break
        except Exception:
            time.sleep(30)
    if files is None:
        return False, "api"
    for p, s in files:
        f = Path(dest)/p
        if not f.exists() or f.stat().st_size != s:
            return False, p
    return True, "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["wave1", "wave2", "model"])
    ap.add_argument("--model", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--fast", action="store_true")
    a = ap.parse_args()
    lim = a.limit or None
    if a.mode == "model":
        lk = gpu_lock()
        out = run_model(a.model, lim, a.fast)
        smoke_record(a.model, out)
        return
    if a.mode == "wave1":
        for k in [k for k, v in MODELS.items() if v["wave"] == 1]:
            lk = gpu_lock()
            out = run_model(k, lim, a.fast)
            smoke_record(k, out)
            del lk
        wave_summary(1, [k for k, v in MODELS.items() if v["wave"] == 1])
        return
    # wave2 relay: wait per model, smoke, run, append
    done = {}
    p = OUT/"wave2_state.json"
    if p.exists():
        done = json.load(open(p))
    while True:
        for k, v in MODELS.items():
            if v["wave"] != 2 or done.get(k) == "done":
                continue
            ok, why = wave2_ready(v)
            if not ok:
                print(f"[wait] {k}: {why}", flush=True)
                continue
            print(f"[ready] {k}", flush=True)
            lk = gpu_lock()
            out = run_model(k, lim, a.fast)
            smoke_record(k, out)
            done[k] = "done"
            json.dump(done, open(p, "w"), indent=1)
            wave_summary(2, [x for x, y in MODELS.items() if y["wave"] == 2])
            del lk
        if all(done.get(k) == "done" for k, v in MODELS.items() if v["wave"] == 2):
            print("WAVE2 COMPLETE", flush=True)
            break
        time.sleep(300)


if __name__ == "__main__":
    main()
