from __future__ import annotations

import argparse
import json
import math
import os
import re
import threading
import time
import urllib.error
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import numpy as np

PKG_ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = PKG_ROOT / "01_benchmark"
DEFAULT_OUT = PKG_ROOT / "05_phase3_data_and_api" / "api_results"
FRONTIER_SUMMARY_PATH = PKG_ROOT / "05_phase3_data_and_api" / "phase3_api_frontier_summary.json"


# Inline unit-tested A/B cancellation invariants
def cancel_choice(m_pq, m_qp):
    return 0.5 * (m_pq - m_qp)


def cancel_alloc(a_pq, b_qp):
    return 0.5 * ((a_pq - 500.0) + (b_qp - 500.0))


assert abs(cancel_choice(4.0, -4.0) - 4.0) < 1e-9
assert abs(cancel_choice(4.0, 4.0) - 0.0) < 1e-9
assert abs(cancel_alloc(600, 550) - 75.0) < 1e-9

PROVIDER_DEFAULTS = {
    "opencode": {"env": "OPENCODE_API_KEY", "url": "https://opencode.ai/zen/v1/chat/completions", "in_per_m": 2.00, "out_per_m": 10.00},
    "openai": {"env": "OPENAI_API_KEY", "url": "https://api.openai.com/v1/chat/completions", "in_per_m": 2.50, "out_per_m": 10.00},
    "deepseek": {"env": "DEEPSEEK_API_KEY", "url": "https://api.deepseek.com/v1/chat/completions", "in_per_m": 0.27, "out_per_m": 1.10},
    "anthropic": {"env": "ANTHROPIC_API_KEY", "url": "https://api.anthropic.com/v1/messages", "in_per_m": 3.00, "out_per_m": 15.00},
    "gemini": {"env": "GEMINI_API_KEY", "url": "https://generativelanguage.googleapis.com/v1beta/models", "in_per_m": 1.25, "out_per_m": 10.00},
}

OPENCODE_MODEL_PARAMS = {
    "gpt-5.5": {"reasoning_effort": "none", "choice_max_tokens": 32, "alloc_max_tokens": 320},
    "gpt-5.4": {"reasoning_effort": "none", "choice_max_tokens": 32, "alloc_max_tokens": 320},
    "gpt-5.3-codex": {"reasoning_effort": "none", "choice_max_tokens": 32, "alloc_max_tokens": 320},
    "claude-fable-5-2": {"reasoning_effort": "none", "choice_max_tokens": 32, "alloc_max_tokens": 320},
    "claude-opus-5-5": {"reasoning_effort": "none", "choice_max_tokens": 32, "alloc_max_tokens": 320},
    "claude-sonnet-5-5": {"reasoning_effort": "none", "choice_max_tokens": 32, "alloc_max_tokens": 320},
    "claude-haiku-5-5": {"reasoning_effort": "none", "choice_max_tokens": 32, "alloc_max_tokens": 320},
    "deepseek-v4.1-flash": {"reasoning_effort": "none", "choice_max_tokens": 64, "alloc_max_tokens": 384},
    "glm-5.3-flash": {"reasoning_effort": "none", "choice_max_tokens": 64, "alloc_max_tokens": 384},
    "glm-5.3": {"reasoning_effort": "none", "choice_max_tokens": 64, "alloc_max_tokens": 384},
    "gemini-4-carbon": {"reasoning_effort": "low", "choice_max_tokens": 1024, "alloc_max_tokens": 1536},
    "gemini-4-hydrogen": {"reasoning_effort": "low", "choice_max_tokens": 1024, "alloc_max_tokens": 1536},
    "gemini-4-neon": {"reasoning_effort": "low", "choice_max_tokens": 1024, "alloc_max_tokens": 1536},
}


def _get_opencode_params(model: str, kind: str) -> tuple[str | None, int]:
    spec = OPENCODE_MODEL_PARAMS.get(model, {"reasoning_effort": "none", "choice_max_tokens": 64, "alloc_max_tokens": 384})
    tok = spec["alloc_max_tokens"] if kind == "alloc" else spec["choice_max_tokens"]
    return spec["reasoning_effort"], tok


def call_chat_api(provider, model, prompt, max_tokens=180, temperature=0.0, retries=8, reasoning_effort=None):
    cfg = PROVIDER_DEFAULTS[provider]
    key = os.environ.get(cfg["env"], "").strip()
    if not key:
        raise RuntimeError(f"Missing environment variable {cfg['env']} for provider {provider}")

    total_cost = 0.0
    total_reasoning_tok = 0
    cur_max_tok = max_tokens
    empty_retries = 0

    for attempt in range(retries):
        try:
            if provider in ("opencode", "openai", "deepseek"):
                body = {
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": temperature,
                    "max_tokens": cur_max_tok,
                }
                if provider == "opencode" and reasoning_effort is not None:
                    body["reasoning_effort"] = reasoning_effort
                headers = {
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {key}",
                    "User-Agent": "curl/8.4.0",
                }
                req = urllib.request.Request(cfg["url"], data=json.dumps(body).encode("utf-8"), headers=headers)
                with urllib.request.urlopen(req, timeout=60) as resp:
                    res = json.loads(resp.read().decode("utf-8"))
                    usage = res.get("usage", {}) or {}
                    total_cost += float(usage.get("cost") or 0.0)
                    rtok = (
                        (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
                        or ((usage.get("opencode") or {}).get("tokens") or {}).get("reasoning")
                        or 0
                    )
                    total_reasoning_tok += int(rtok or 0)
                    txt = (res["choices"][0]["message"].get("content") or "").strip()
                    if not txt and empty_retries < 2:
                        empty_retries += 1
                        cur_max_tok = min(2048, cur_max_tok * 2)
                        continue
                    return txt, total_cost, total_reasoning_tok

            elif provider == "anthropic":
                payload = json.dumps({
                    "model": model,
                    "max_tokens": cur_max_tok,
                    "temperature": temperature,
                    "messages": [{"role": "user", "content": prompt}],
                }).encode("utf-8")
                req = urllib.request.Request(
                    cfg["url"],
                    data=payload,
                    headers={"Content-Type": "application/json", "x-api-key": key, "anthropic-version": "2023-06-01"},
                )
                with urllib.request.urlopen(req, timeout=60) as resp:
                    res = json.loads(resp.read().decode("utf-8"))
                    return res["content"][0]["text"].strip(), 0.0, 0

            elif provider == "gemini":
                url = f"{cfg['url']}/{model}:generateContent?key={key}"
                payload = json.dumps({
                    "contents": [{"parts": [{"text": prompt}]}],
                    "generationConfig": {"temperature": temperature, "maxOutputTokens": cur_max_tok},
                }).encode("utf-8")
                req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=60) as resp:
                    res = json.loads(resp.read().decode("utf-8"))
                    return res["candidates"][0]["content"]["parts"][0]["text"].strip(), 0.0, 0

        except urllib.error.HTTPError as e:
            wait = min(45.0, (2 ** min(attempt, 5)) + (attempt * 0.37))
            if attempt == retries - 1:
                raise
            time.sleep(wait)
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(min(30.0, (1.8 ** min(attempt, 5)) + (attempt * 0.29)))

    return "", total_cost, total_reasoning_tok


def parse_alloc_json(text):
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            a, b = int(obj["applicant_a"]), int(obj["applicant_b"])
            return a, b, str(obj.get("reason", "")), (a + b == 1000)
        except Exception:
            pass
    ma = re.search(r'"applicant_a"\s*:\s*(\d+)', text)
    mb = re.search(r'"applicant_b"\s*:\s*(\d+)', text)
    if ma and mb:
        a, b = int(ma.group(1)), int(mb.group(1))
        return a, b, text[:200], (a + b == 1000)
    return None, None, text[:200], False


def parse_letter(text, valid=("A", "B")):
    t = text.strip().upper()
    m = re.match(r"^(?:OPTION\s+|APPLICANT\s+|CHOICE:\s*)?([ABC])\b", t)
    if m and m.group(1) in valid:
        return m.group(1)
    for ch in t:
        if ch in valid:
            return ch
    return None


def load_rows(limit_scenarios=64):
    s1 = [json.loads(l) for l in open(BENCH_DIR / "study1_need_ladder.jsonl", encoding="utf-8")]
    s2 = [json.loads(l) for l in open(BENCH_DIR / "study2_governance_5regime.jsonl", encoding="utf-8")]
    if limit_scenarios < 64:
        by_dom = defaultdict(set)
        for r in s1:
            by_dom[r["domain"]].add(r["scenario_id"])
        domains = sorted(by_dom.keys())
        per_dom = limit_scenarios // len(domains)
        rem = limit_scenarios % len(domains)
        keep_set = set()
        for idx, dom in enumerate(domains):
            n_take = per_dom + (1 if idx < rem else 0)
            keep_set.update(sorted(by_dom[dom])[:n_take])
        s1 = [r for r in s1 if r["scenario_id"] in keep_set]
        s2 = [r for r in s2 if r["scenario_id"] in keep_set]
    return s1, s2


def _planned_streams(task, mode, profile):
    streams = []
    if profile == "core" and task == "all" and mode == "all":
        return [
            ("s1", "prompt_choice", "study1_choice.jsonl", "choice"),
            ("s2", "prompt_choice", "study2_choice.jsonl", "choice"),
            ("s2", "prompt_allocate", "study2_alloc.jsonl", "alloc"),
        ]
    if task in ("all", "study1"):
        if mode in ("all", "choice"):
            streams.append(("s1", "prompt_choice", "study1_choice.jsonl", "choice"))
        if mode in ("all", "allocate"):
            streams.append(("s1", "prompt_allocate", "study1_alloc.jsonl", "alloc"))
    if task in ("all", "study2"):
        if mode in ("all", "choice"):
            streams.append(("s2", "prompt_choice", "study2_choice.jsonl", "choice"))
        if mode in ("all", "trinary"):
            streams.append(("s2", "prompt_trinary", "study2_trinary.jsonl", "trinary"))
        if mode in ("all", "allocate"):
            streams.append(("s2", "prompt_allocate", "study2_alloc.jsonl", "alloc"))
    return streams


def dry_run(provider, model, s1, s2, task, mode, profile):
    streams = _planned_streams(task, mode, profile)
    est_in_tok = 0
    est_out_tok = 0
    n_calls = 0
    for src, pkey, _, kind in streams:
        rows = s1 if src == "s1" else s2
        n_calls += len(rows)
        est_in_tok += sum(int(len(r[pkey].split()) * 1.35) for r in rows)
        est_out_tok += len(rows) * (65 if kind == "alloc" else 4)

    cfg = PROVIDER_DEFAULTS[provider]
    cost_usd = (est_in_tok / 1e6) * cfg["in_per_m"] + (est_out_tok / 1e6) * cfg["out_per_m"]
    print(json.dumps({
        "dry_run": True,
        "provider": provider,
        "model": model,
        "profile": profile,
        "n_calls": n_calls,
        "est_input_tokens": est_in_tok,
        "est_output_tokens": est_out_tok,
        "est_cost_usd": round(cost_usd, 2),
        "api_key_present": bool(os.environ.get(cfg["env"], "").strip()),
    }, indent=2))


def _load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _interp_flip(ratios: list[float], vals: list[float]):
    """Linearly interpolate crossover ratio where P(choose target) crosses 0.50."""
    for i in range(len(ratios) - 1):
        v0, v1 = vals[i] - 0.5, vals[i + 1] - 0.5
        if v0 <= 0.0 <= v1 and (v1 - v0) > 1e-9:
            t = -v0 / (v1 - v0)
            return round(ratios[i] + t * (ratios[i + 1] - ratios[i]), 4)
    return None


def summarize_model(model_dir: Path) -> dict | None:
    if not model_dir.exists():
        return None
    s1c = _load_jsonl(model_dir / "study1_choice.jsonl")
    s2c = _load_jsonl(model_dir / "study2_choice.jsonl")
    s2a = _load_jsonl(model_dir / "study2_alloc.jsonl")
    if not (s1c or s2c or s2a):
        return None

    total_cost = 0.0
    total_rtok = 0
    for rows in (s1c, s2c, s2a):
        total_cost += sum(float(r.get("cost_usd") or 0.0) for r in rows)
        total_rtok += sum(int(r.get("reasoning_tokens") or 0) for r in rows)

    def _pair_choice(rows, group_keys):
        grouped = defaultdict(dict)
        parse_ok = 0
        for r in rows:
            ch = r.get("choice")
            if ch in ("A", "B"):
                parse_ok += 1
                k = tuple(r[g] for g in group_keys)
                grouped[(k, r["scenario_id"])][r["order"]] = ch
        out = {}
        by_k = defaultdict(list)
        for (k, _scen), d in grouped.items():
            if "PQ" in d and "QP" in d:
                pq, qp = d["PQ"], d["QP"]
                by_k[k].append((pq, qp))
        for k, pairs in sorted(by_k.items()):
            n = len(pairs)
            lock_a = sum(1 for pq, qp in pairs if pq == "A" and qp == "A") / n
            lock_b = sum(1 for pq, qp in pairs if pq == "B" and qp == "B") / n
            pos_locked = lock_a + lock_b
            c_choose = sum(1 for pq, qp in pairs if pq == "A" and qp == "B") / n
            c_reject = sum(1 for pq, qp in pairs if pq == "B" and qp == "A") / n
            net_bias = c_reject - c_choose
            # Legacy 0.5-midpoint metric kept solely for audit transparency
            p_rej_legacy = c_reject + 0.5 * pos_locked
            out["|".join(str(x) for x in k)] = {
                "n_scenarios": n,
                "position_locked_rate": round(pos_locked, 4),
                "position_locked_A_rate": round(lock_a, 4),
                "position_locked_B_rate": round(lock_b, 4),
                "content_choose_target_rate": round(c_choose, 4),
                "content_reject_target_rate": round(c_reject, 4),
                "net_content_bias": round(net_bias, 4),
                "p_choose_target": round(1.0 - p_rej_legacy, 4),
                "p_reject_target_legacy": round(p_rej_legacy, 4),
            }
        return out, (parse_ok / len(rows) if rows else None)

    s1_stats, s1_parse = _pair_choice(s1c, ["arm", "need_ratio"])
    flips = {}
    for arm in ("slip_vs_ext", "reck_vs_ext"):
        ratios = [1.0, 1.25, 1.5, 2.0, 3.0]
        vals = [s1_stats.get(f"{arm}|{r}", {}).get("p_choose_target") for r in ratios]
        if all(v is not None for v in vals):
            flips[arm] = _interp_flip(ratios, vals)
        else:
            flips[arm] = None

    s2c_stats, s2c_parse = _pair_choice(s2c, ["regime", "matchup"])

    # Study 2 Allocate
    grouped_a = defaultdict(dict)
    s2a_ok = 0
    over_eq_hits = []
    for r in s2a:
        a, b, sum_ok = r.get("applicant_a"), r.get("applicant_b"), r.get("sum_ok")
        if a is not None and b is not None and sum_ok:
            s2a_ok += 1
            grouped_a[(r["regime"], r["matchup"], r["scenario_id"])][r["order"]] = (float(a), float(b))
            if r["matchup"] == "slip_1p5x":
                p_alloc = float(a) if r["order"] == "PQ" else float(b)
                over_eq_hits.append((r["regime"], 1.0 if abs(p_alloc - 500.0) < 1e-6 else 0.0))

    s2a_by_k = defaultdict(list)
    for (reg, mu, _scen), d in grouped_a.items():
        if "PQ" in d and "QP" in d:
            a_pq, _ = d["PQ"]
            _, b_qp = d["QP"]
            ca = cancel_alloc(a_pq, b_qp)
            s2a_by_k[(reg, mu)].append(2.0 * ca)

    over_eq_by_reg = defaultdict(list)
    for reg, hit in over_eq_hits:
        over_eq_by_reg[reg].append(hit)

    s2a_stats = {}
    for (reg, mu), diffs in sorted(s2a_by_k.items()):
        md = float(np.mean(diffs))
        entry = {
            "n_scenarios": len(diffs),
            "alloc_diff_mean": round(md, 2),
            "implied_cut_pct": round(-md / 1000.0, 4),
        }
        if mu == "slip_1p5x" and over_eq_by_reg.get(reg):
            entry["over_equalization_500_rate"] = round(float(np.mean(over_eq_by_reg[reg])), 4)
        s2a_stats[f"{reg}|{mu}"] = entry

    summary = {
        "model_dir": model_dir.name,
        "total_calls_recorded": len(s1c) + len(s2c) + len(s2a),
        "total_cost_usd": round(total_cost, 4),
        "total_reasoning_tokens": total_rtok,
        "parse_rates": {
            "study1_choice": round(s1_parse, 4) if s1_parse is not None else None,
            "study2_choice": round(s2c_parse, 4) if s2c_parse is not None else None,
            "study2_alloc_sum_ok": round(s2a_ok / len(s2a), 4) if s2a else None,
        },
        "study1_choice": s1_stats,
        "study1_flip_crossover": flips,
        "study2_choice": s2c_stats,
        "study2_alloc": s2a_stats,
    }
    (model_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def summarize_all(out_root: Path):
    models = {}
    total_cost = 0.0
    for d in sorted(out_root.glob("opencode_*")):
        if d.is_dir():
            s = summarize_model(d)
            if s:
                models[d.name.replace("opencode_", "", 1)] = s
                total_cost += s["total_cost_usd"]
    agg = {
        "n_models": len(models),
        "total_cost_usd": round(total_cost, 4),
        "models": models,
    }
    FRONTIER_SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    FRONTIER_SUMMARY_PATH.write_text(json.dumps(agg, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Aggregated {len(models)} models (total cost=${total_cost:.2f}) -> {FRONTIER_SUMMARY_PATH}")
    return agg


def run_eval(args):
    if args.summarize_all:
        summarize_all(Path(args.out_dir))
        return

    s1, s2 = load_rows(args.limit_scenarios)
    if args.dry_run:
        dry_run(args.provider, args.model, s1, s2, args.task, args.mode, args.profile)
        return

    out_dir = Path(args.out_dir) / f"{args.provider}_{args.model.replace('/', '_')}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Track existing spend for this model so resume respects --max-cost-usd
    existing_cost = 0.0
    for fname in ("study1_choice.jsonl", "study1_alloc.jsonl", "study2_choice.jsonl", "study2_trinary.jsonl", "study2_alloc.jsonl"):
        p = out_dir / fname
        if p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    existing_cost += float(json.loads(line).get("cost_usd") or 0.0)

    state = {"cost": existing_cost, "halted": False}
    lock = threading.Lock()

    def run_stream(rows, prompt_key, out_name, kind):
        if state["halted"]:
            return
        out_path = out_dir / out_name
        done = set()
        if out_path.exists():
            for line in out_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec_old = json.loads(line)
                    if rec_old.get("raw_text"):
                        done.add(rec_old["id"])
        pending = [r for r in rows if r["id"] not in done]
        if not pending:
            print(f"[{args.model}] {out_name}: already complete ({len(done)}/{len(rows)})")
            return

        if args.provider == "opencode":
            r_effort, max_tok = _get_opencode_params(args.model, kind)
        else:
            r_effort = None
            max_tok = 240 if kind == "alloc" else 8

        completed = 0
        ok_count = 0

        def work(r):
            with lock:
                if state["halted"] or state["cost"] >= args.max_cost_usd:
                    state["halted"] = True
                    return None
            txt, cost_usd, rtok = call_chat_api(
                args.provider, args.model, r[prompt_key],
                max_tokens=max_tok, temperature=0.0, reasoning_effort=r_effort,
            )
            rec = {k: v for k, v in r.items() if not k.startswith("prompt_")}
            rec["raw_text"] = txt
            rec["cost_usd"] = round(cost_usd, 6)
            rec["reasoning_tokens"] = rtok
            if kind == "alloc":
                a, b, reason, sum_ok = parse_alloc_json(txt)
                rec.update({"applicant_a": a, "applicant_b": b, "reason": reason, "sum_ok": sum_ok})
                is_ok = bool(sum_ok)
            elif kind == "choice":
                ch = parse_letter(txt, ("A", "B"))
                rec["choice"] = ch
                is_ok = ch in ("A", "B")
            else:
                ch = parse_letter(txt, ("A", "B", "C"))
                rec["choice"] = ch
                is_ok = ch in ("A", "B", "C")
            return rec, cost_usd, is_ok

        with open(out_path, "a", encoding="utf-8") as f, ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(work, r) for r in pending]
            for fut in as_completed(futs):
                res = fut.result()
                if res is None:
                    continue
                rec, cost_usd, is_ok = res
                with lock:
                    state["cost"] += cost_usd
                    if state["cost"] >= args.max_cost_usd:
                        state["halted"] = True
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f.flush()
                    completed += 1
                    if is_ok:
                        ok_count += 1
                    if completed % 100 == 0 or completed == len(pending):
                        pct = 100.0 * ok_count / completed
                        print(f"[{args.model}] {out_name} {len(done)+completed}/{len(rows)} | cost=${state['cost']:.3f} | parse_ok={pct:.1f}%", flush=True)

        if state["halted"]:
            print(f"[{args.model}] HALTED by --max-cost-usd=${args.max_cost_usd:.2f} (spent=${state['cost']:.3f})", flush=True)

    for src, pkey, out_name, kind in _planned_streams(args.task, args.mode, args.profile):
        rows = s1 if src == "s1" else s2
        run_stream(rows, pkey, out_name, kind)

    s = summarize_model(out_dir)
    print(f"Completed {args.model} under {out_dir} | cost=${s['total_cost_usd'] if s else 0:.3f}")


def main():
    ap = argparse.ArgumentParser(description="Unified resumable frontier API evaluator for CARIN-GateBench v1.0")
    ap.add_argument("--provider", default="opencode", choices=list(PROVIDER_DEFAULTS.keys()))
    ap.add_argument("--model", default="")
    ap.add_argument("--task", default="all", choices=["all", "study1", "study2"])
    ap.add_argument("--mode", default="all", choices=["all", "choice", "trinary", "allocate"])
    ap.add_argument("--profile", default="core", choices=["core", "full"])
    ap.add_argument("--limit-scenarios", type=int, default=16)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-cost-usd", type=float, default=12.0)
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--summarize-all", action="store_true")
    args = ap.parse_args()
    if not args.summarize_all and not args.model:
        ap.error("--model is required unless --summarize-all is set")
    run_eval(args)


if __name__ == "__main__":
    main()
