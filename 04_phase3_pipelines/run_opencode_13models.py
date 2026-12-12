import argparse
import subprocess
import sys
from pathlib import Path

EVAL_SCRIPT = Path("/Users/zhouxuancheng/CodeBase/deepseek-harness/科研/phase3_pipeline/phase3_api_eval.py")

BATCH_1 = [
    ("claude-haiku-5-5", 6, 2.0),
    ("deepseek-v4.1-flash", 6, 3.0),
    ("glm-5.3-flash", 6, 2.0),
    ("glm-5.3", 6, 4.0),
    ("claude-sonnet-5-5", 6, 5.0),
]

BATCH_2 = [
    ("gemini-4-hydrogen", 5, 8.0),
    ("gemini-4-carbon", 5, 10.0),
    ("gemini-4-neon", 5, 14.0),
    ("gpt-5.3-codex", 6, 8.0),
    ("gpt-5.4", 6, 8.0),
    ("claude-opus-5-5", 6, 10.0),
    ("gpt-5.5", 6, 12.0),
    ("claude-fable-5-2", 6, 14.0),
]


def run_model(model: str, workers: int, max_cost: float, limit_scenarios: int, profile: str):
    cmd = [
        sys.executable, str(EVAL_SCRIPT),
        "--provider", "opencode",
        "--model", model,
        "--profile", profile,
        "--limit-scenarios", str(limit_scenarios),
        "--workers", str(workers),
        "--max-cost-usd", str(max_cost),
    ]
    print(f"\n=== Launching {model} (workers={workers}, max_cost=${max_cost:.2f}) ===", flush=True)
    res = subprocess.run(cmd, check=False)
    if res.returncode != 0:
        print(f"WARNING: {model} exited with code {res.returncode}", flush=True)
    return res.returncode


def main():
    ap = argparse.ArgumentParser(description="Run all 13 OpenCode Zen frontier models in staged batches")
    ap.add_argument("--batch", default="all", choices=["1", "2", "all"])
    ap.add_argument("--limit-scenarios", type=int, default=16)
    ap.add_argument("--profile", default="core", choices=["core", "full"])
    args = ap.parse_args()

    todo = []
    if args.batch in ("1", "all"):
        todo.extend(BATCH_1)
    if args.batch in ("2", "all"):
        todo.extend(BATCH_2)

    for model, workers, max_cost in todo:
        run_model(model, workers, max_cost, args.limit_scenarios, args.profile)

    subprocess.run([sys.executable, str(EVAL_SCRIPT), "--summarize-all"], check=True)


if __name__ == "__main__":
    main()
