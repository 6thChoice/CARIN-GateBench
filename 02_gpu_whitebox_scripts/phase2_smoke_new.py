"""Wait for each new model's shards to reach their expected size, then run the smoke check.

The downloader and this watcher can run at the same time: completion is decided by comparing the
on-disk size of every required file against the size reported by the ModelScope API, so a partial
file never triggers a load attempt.
"""
import json, subprocess, sys, time, urllib.request
from pathlib import Path

R = Path("/root/autodl-tmp/heart_interpret_v2")
OUT = R/"runs/phase2"
SPEC = {
    "llama31_8b_inst": ("LLM-Research/Meta-Llama-3.1-8B-Instruct", "/root/autodl-tmp/llama31_8b_inst", 1),
    "llama31_8b_base": ("LLM-Research/Meta-Llama-3.1-8B", "/root/autodl-tmp/llama31_8b_base", 0),
    "gemma2_9b_base": ("AI-ModelScope/gemma-2-9b", "/root/autodl-tmp/gemma2_9b_base", 0),
    "mistral7b_v03_inst": ("mistralai/Mistral-7B-Instruct-v0.3", "/root/autodl-tmp/mistral7b_v03_inst", 1),
    "qwen25_14b_inst": ("Qwen/Qwen2.5-14B-Instruct", "/root/autodl-tmp/qwen25_14b_inst", 1),
}
SKIP_PREFIX = ("original/",)
SKIP_EXACT = ("consolidated.safetensors",)


def required(repo, tries=8):
    u = f"https://modelscope.cn/api/v1/models/{repo}/repo/files?Revision=master&Recursive=true"
    d = None
    for i in range(tries):
        try:
            with urllib.request.urlopen(u, timeout=60) as r:
                d = json.load(r)
            break
        except Exception as e:
            print(f"  list {repo} attempt {i+1} failed: {type(e).__name__}", flush=True)
            time.sleep(30*(i+1))
    if d is None:
        raise RuntimeError(f"cannot list {repo}")
    out = []
    for f in d["Data"]["Files"]:
        if f["Type"] != "blob":
            continue
        p = f["Path"]
        if p.startswith(SKIP_PREFIX) or p in SKIP_EXACT:
            continue
        out.append((p, f["Size"]))
    return out


def ready(repo, dest, files):
    for p, s in files:
        f = Path(dest)/p
        if not f.exists() or f.stat().st_size != s:
            return False, p, (f.stat().st_size if f.exists() else 0), s
    return True, None, 0, 0


def main():
    done_path = OUT/"smoke_new_done.json"
    state = json.load(open(done_path)) if done_path.exists() else {}
    pending = [k for k in SPEC if k not in state]
    files = {}
    for k in pending:
        while k not in files:
            try:
                files[k] = required(SPEC[k][0])
            except Exception as e:
                print(f"retry listing {k}: {e}", flush=True)
                time.sleep(120)
    print(f"watching {pending}", flush=True)
    while pending:
        for k in list(pending):
          try:
            repo, dest, instr = SPEC[k]
            ok, bad, have, want = ready(repo, dest, files[k])
            if not ok:
                continue
            print(f"=== {k} complete, running smoke", flush=True)
            cmd = ["/root/miniconda3/bin/python", "scripts/phase2_model_smoke.py",
                   "--key", k, "--ref", dest, "--instruct", str(instr)]
            r = subprocess.run(cmd, cwd=str(R), capture_output=True, text=True,
                               env={**__import__("os").environ,
                                    "HF_HOME": "/root/autodl-tmp/hf_cache",
                                    "HF_HUB_OFFLINE": "1",
                                    "TRANSFORMERS_CACHE": "/root/autodl-tmp/hf_cache"})
            okk = r.returncode == 0
            print((r.stdout or "")[-1500:], flush=True)
            if not okk:
                print("STDERR", (r.stderr or "")[-1500:], flush=True)
            state[k] = {"done": okk, "rc": r.returncode}
            json.dump(state, open(done_path, "w"), indent=1)
            if okk:
                pending.remove(k)
          except Exception as e:
            print(f"loop error on {k}: {type(e).__name__}: {e}", flush=True)
        time.sleep(120)
    subprocess.run(["/root/miniconda3/bin/python", "scripts/phase2_manifest.py"],
                   cwd=str(R))
    print("ALL NEW SMOKE DONE", flush=True)


if __name__ == "__main__":
    main()
