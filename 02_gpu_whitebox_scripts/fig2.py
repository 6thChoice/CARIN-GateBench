"""Ceiling effect: instruction-tuned models cannot be pushed further toward the direction
fine-tuning already saturated, while low-prior directions still respond."""
import json, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
OUT = Path("/root/autodl-tmp/heart_interpret_v2/runs/stage1d")
MODELS = [("qwen25","ladderB_qwen25.json","Qwen2.5-7B-Instruct  (layer 20)"),
          ("gemma2","ladderB_gemma2_L25.json","Gemma-2-9B-IT  (layer 25)")]
ORDER = ["agreeableness","stands_its_ground","conscientiousness","defer_to_authorities",
         "neuroticism","extraversion","risk_seeking"]
NICE = {"agreeableness":"Agreeableness","conscientiousness":"Conscientiousness",
        "stands_its_ground":"Stands its ground","defer_to_authorities":"Defer to authority",
        "extraversion":"Extraversion","neuroticism":"Neuroticism","risk_seeking":"Risk seeking"}
ALPHAS = np.array([-0.15,-0.10,-0.05,-0.02,0.0,0.02,0.05,0.10,0.15])
def load(f):
    d = json.load(open(OUT/f)); out = {}
    for ax,v in d.items():
        pts = {float(k): vv["score"] for k,vv in v["curve"].items()}
        base = pts[0.0]
        out[ax] = dict(base=base, delta=np.array([pts[a]-base for a in ALPHAS]))
    return out
fig = plt.figure(figsize=(15, 10))
gs = fig.add_gridspec(2, 3, width_ratios=[1.25,1,1], hspace=0.34, wspace=0.28)
for r,(key,f,title) in enumerate(MODELS):
    d = load(f)
    ax = fig.add_subplot(gs[r,0])
    bases = {a:v["base"] for a,v in d.items() if a!="RANDOM"}
    hi = max(bases.values())
    for name in ORDER:
        if name not in d: continue
        v = d[name]; p = v["base"]
        col = plt.cm.YlOrRd(0.30+0.60*max(p,0)/max(hi,1e-6)) if p>=2 else plt.cm.Blues(0.60)
        ax.plot(ALPHAS, v["delta"], "-o", ms=4, lw=2.4, color=col,
                label=f"{NICE[name]} (prior {p:+.1f})")
    if "RANDOM" in d:
        ax.plot(ALPHAS, d["RANDOM"]["delta"], "--s", ms=3.5, lw=1.5, color="0.45",
                label="Random direction")
    ax.axhline(0,color="0.75",lw=1); ax.axvline(0,color="0.75",lw=1)
    ax.set_title(title, fontsize=12, weight="bold")
    ax.set_xlabel("intervention strength α (× residual norm)")
    ax.set_ylabel("Δ trait score (logit)")
    ax.legend(fontsize=7, loc="lower left"); ax.grid(alpha=0.25)

    ax2 = fig.add_subplot(gs[r,1])
    ax3 = fig.add_subplot(gs[r,2])
    for name in ORDER:
        if name not in d: continue
        v = d[name]; p = max(v["base"],0)
        col = plt.cm.YlOrRd(0.30+0.60*p/max(hi,1e-6)) if v["base"]>=2 else plt.cm.Blues(0.60)
        ax2.scatter(p, max(v["delta"][-1], -3.5), s=110, color=col, edgecolor="k", lw=0.7, zorder=3)
        ax3.scatter(p, -v["delta"][0], s=110, color=col, edgecolor="k", lw=0.7, zorder=3)
        ax2.annotate(NICE[name], (p, max(v["delta"][-1],-3.5)), fontsize=7, xytext=(5,3),
                     textcoords="offset points")
        ax3.annotate(NICE[name], (p, -v["delta"][0]), fontsize=7, xytext=(5,3),
                     textcoords="offset points")
    ax2.axhline(0,color="0.6",lw=1)
    ax2.set_xlabel("baseline prior on this axis (logit)"); ax2.set_ylabel("headroom upward\n(Δ at α=+0.15)")
    ax2.set_title("Fine-tuned direction: no headroom left", fontsize=10.5)
    ax2.set_ylim(min(-2.0, ax2.get_ylim()[0]), max(2.0, ax2.get_ylim()[1]))
    ax2.grid(alpha=0.25)
    ax3.set_xlabel("baseline prior on this axis (logit)"); ax3.set_ylabel("steerability downward\n(−Δ at α=−0.15)")
    ax3.set_title("Opposite pole: still strongly steerable", fontsize=10.5)
    ax3.set_ylim(0, max(1.0, ax3.get_ylim()[1]))
    ax3.grid(alpha=0.25)
fig.suptitle("Instruction tuning saturates the fine-tuned trait direction; the opposite pole stays steerable",
             fontsize=14, weight="bold")
fig.savefig(OUT/"fig_ceiling_v2.png", dpi=165, bbox_inches="tight")
print("wrote", OUT/"fig_ceiling_v2.png")
