import json, urllib.request
REPOS = {
 "llama31_8b_inst": "meta-llama/Llama-3.1-8B-Instruct",
 "llama31_8b_base": "meta-llama/Llama-3.1-8B",
 "gemma2_9b_base": "google/gemma-2-9b",
 "mistral7b_v03_inst": "mistralai/Mistral-7B-Instruct-v0.3",
 "qwen25_14b_inst": "Qwen/Qwen2.5-14B-Instruct",
}
for key, repo in REPOS.items():
    for base in ["https://hf-mirror.com", "https://huggingface.co"]:
        try:
            with urllib.request.urlopen(f"{base}/api/models/{repo}/tree/main", timeout=25) as r:
                data = json.load(r)
            files = [(d["path"], d.get("size", 0)) for d in data if d["type"] == "file"]
            tot = sum(s for _, s in files)
            print(f"{key:20s} {repo:40s} via {base.split('//')[1]:16s} files={len(files)} total={tot/1e9:.1f} GB")
            print("    big:", [f for f, s in files if s > 1e8][:8])
            break
        except Exception as e:
            print(f"{key:20s} {repo:40s} via {base.split('//')[1]:16s} ERR {type(e).__name__}: {e}")
