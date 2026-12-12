"""Phase 2a model downloader: ModelScope mirrors, 16 parallel streams, resumable.

File lists come from the ModelScope API. `original/` (Llama's consolidated .pth) and
`consolidated.safetensors` (Mistral's duplicate) are skipped because the sharded safetensors
reproduce the same weights.
"""
import json, subprocess, sys, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPOS = {
    "llama31_8b_inst": ("LLM-Research/Meta-Llama-3.1-8B-Instruct", "/root/autodl-tmp/llama31_8b_inst"),
    "llama31_8b_base": ("LLM-Research/Meta-Llama-3.1-8B", "/root/autodl-tmp/llama31_8b_base"),
    "gemma2_9b_base": ("AI-ModelScope/gemma-2-9b", "/root/autodl-tmp/gemma2_9b_base"),
    "mistral7b_v03_inst": ("mistralai/Mistral-7B-Instruct-v0.3", "/root/autodl-tmp/mistral7b_v03_inst"),
    "qwen25_14b_inst": ("Qwen/Qwen2.5-14B-Instruct", "/root/autodl-tmp/qwen25_14b_inst"),
}
SKIP_PREFIX = ("original/",)
SKIP_EXACT = ("consolidated.safetensors",)
lock = threading.Lock()
done = {"ok": 0, "fail": 0, "bytes": 0}


def list_files(repo):
    u = f"https://modelscope.cn/api/v1/models/{repo}/repo/files?Revision=master&Recursive=true"
    with urllib.request.urlopen(u, timeout=40) as r:
        d = json.load(r)
    out = []
    for f in d["Data"]["Files"]:
        if f["Type"] != "blob":
            continue
        p = f["Path"]
        if p.startswith(SKIP_PREFIX) or p in SKIP_EXACT:
            continue
        out.append((p, f["Size"]))
    return out


def fetch(repo, dest, path, size):
    url = f"https://modelscope.cn/models/{repo}/resolve/master/{path}"
    target = Path(dest)/path
    target.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(6):
        r = subprocess.run(["curl", "-sL", "-C", "-", "--retry", "4", "--retry-delay", "3",
                            "--retry-all-errors", "--max-time", "3600", "-o", str(target), url],
                           capture_output=True)
        have = target.stat().st_size if target.exists() else 0
        if have >= size:
            with lock:
                done["ok"] += 1
                done["bytes"] += have
            print(f"OK   {path} {have/1e9:.2f} GB", flush=True)
            return
        time.sleep(3*(attempt+1))
    with lock:
        done["fail"] += 1
    print(f"FAIL {path} have={target.stat().st_size if target.exists() else 0}/{size}", flush=True)


def main(keys=None):
    tasks = []
    for key, (repo, dest) in REPOS.items():
        if keys and key not in keys:
            continue
        files = list_files(repo)
        tot = sum(s for _, s in files)
        print(f"{key}: {repo} -> {dest} files={len(files)} total={tot/1e9:.1f} GB", flush=True)
        for p, s in files:
            tasks.append((repo, dest, p, s))
    print(f"TOTAL tasks {len(tasks)} bytes {sum(t[3] for t in tasks)/1e9:.1f} GB", flush=True)
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=16) as ex:
        futs = [ex.submit(fetch, *t) for t in tasks]
        while any(f.running() for f in futs):
            time.sleep(60)
            el = time.time()-t0
            rate = done["bytes"]/max(el, 1)/1e6
            print(f"[progress] ok={done['ok']}/{len(tasks)} fail={done['fail']} "
                  f"{done['bytes']/1e9:.1f} GB in {el/60:.0f} min ({rate:.1f} MB/s)", flush=True)
        for f in futs:
            f.result()
    print(f"DONE ok={done['ok']} fail={done['fail']} {done['bytes']/1e9:.1f} GB "
          f"in {(time.time()-t0)/60:.0f} min", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or None)
