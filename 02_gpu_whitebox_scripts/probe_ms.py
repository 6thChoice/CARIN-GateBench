import json, urllib.request
CAND = {
 "llama31_8b_inst": ["LLM-Research/Meta-Llama-3.1-8B-Instruct", "meta-llama/Llama-3.1-8B-Instruct"],
 "llama31_8b_base": ["LLM-Research/Meta-Llama-3.1-8B", "meta-llama/Llama-3.1-8B"],
 "gemma2_9b_base": ["AI-ModelScope/gemma-2-9b", "google/gemma-2-9b"],
 "mistral7b_v03_inst": ["AI-ModelScope/Mistral-7B-Instruct-v0.3", "mistralai/Mistral-7B-Instruct-v0.3"],
 "qwen25_14b_inst": ["Qwen/Qwen2.5-14B-Instruct"],
}
for key, cands in CAND.items():
    for repo in cands:
        try:
            u = f"https://modelscope.cn/api/v1/models/{repo}/repo/files?Revision=master&Recursive=true"
            with urllib.request.urlopen(u, timeout=25) as r:
                d = json.load(r)
            if d.get("Code") != 200:
                print(f"{key:20s} {repo:45s} Code={d.get('Code')}"); continue
            files = [(f["Path"], f["Size"]) for f in d["Data"]["Files"] if f["Type"] == "blob"]
            big = [(p, s) for p, s in files if s > 5e7]
            print(f"{key:20s} {repo:45s} OK files={len(files)} big={len(big)} total={sum(s for _,s in files)/1e9:.1f} GB")
            print("     ", [p for p, _ in big][:9])
            break
        except Exception as e:
            print(f"{key:20s} {repo:45s} ERR {type(e).__name__}")
