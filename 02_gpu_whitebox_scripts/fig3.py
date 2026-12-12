import json, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
OUT = Path("/root/autodl-tmp/heart_interpret_v2/runs/stage1d")
MODELS = [("ladderB_qwen25.json","Qwen2.5-7B-Instruct  (layer 20)"),
          ("ladderB_gemma2_L25.json","Gemma-2-9B-IT  (layer 25)")]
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
        b = pts[0.0]; out[ax] = dict(base=b, delta=np.array([pts[a]-b for a in ALPHAS]))
    return out
fig = plt.figure(figsize=(15.5, 10.2))
gs = fig.add_gridspec(2,3, width_ratios=[1.3,1,1], hspace=0.36, wspace=0.30)
for r,(f,title) in enumerate(MODELS):
    d = load(f); hi = max(v["base"] for a,v in d.items() if a!="RANDOM")
    ax = fig.add_subplot(gs[r,0])
    for name in ORDER:
        if name not in d: continue
        v=d[name]; p=v["base"]
        col = plt.cm.YlOrRd(0.28+0.62*max(p,0)/max(hi,1e-6)) if p>=2 else plt.cm.Blues(0.62)
        ax.plot(ALPHAS, v["delta"], "-o", ms=4, lw=2.5, color=col,
                label=f"{NICE[name]}  (prior {p:+.1f})")
    if "RANDOM" in d:
        ax.plot(ALPHAS, d["RANDOM"]["delta"], "--s", ms=3.5, lw=1.5, color="0.45",
                label="Random direction (control)")
    ax.axhline(0,color="0.75",lw=1); ax.axvline(0,color="0.75",lw=1)
    ax.set_title(title, fontsize=12.5, weight="bold")
    ax.set_xlabel("intervention strength α  (× median residual norm)")
    ax.set_ylabel("Δ trait score  (logit)")
    ax.legend(fontsize=7.2, loc="lower left", framealpha=0.92); ax.grid(alpha=0.25)

    ax2 = fig.add_subplot(gs[r,1]); ax3 = fig.add_subplot(gs[r,2])
    pts2, pts3 = [], []
    for name in ORDER:
        if name not in d: continue
        v=d[name]; p=max(v["base"],0)
        col = plt.cm.YlOrRd(0.28+0.62*p/max(hi,1e-6)) if v["base"]>=2 else plt.cm.Blues(0.62)
        pts2.append((p, v["delta"][-1], NICE[name], col))
        pts3.append((p, -v["delta"][0], NICE[name], col))
    for a,pt in ((ax2,pts2),(ax3,pts3)):
        for i,(x,y,lab,col) in enumerate(sorted(pt)):
            a.scatter(x,y,s=120,color=col,edgecolor="k",lw=0.7,zorder=3)
        a.axhline(0,color="0.6",lw=1); a.grid(alpha=0.25)
        a.set_xlabel("baseline prior on this axis (logit)")
    for i,(x,y,lab,col) in enumerate(sorted(pts2)):
        ax2.annotate(lab,(x,y),fontsize=7.2, xytext=(6, 6 if i%2==0 else -12),
                     textcoords="offset points")
    for i,(x,y,lab,col) in enumerate(sorted(pts3)):
        ax3.annotate(lab,(x,y),fontsize=7.2, xytext=(6, 6 if i%2==0 else -12),
                     textcoords="offset points")
    ax2.set_ylabel("headroom upward  (Δ at α = +0.15)")
    ax2.set_title("Pushing further into the fine-tuned pole", fontsize=10.5)
    ax3.set_ylabel("steerability downward  (−Δ at α = −0.15)")
    ax3.set_title("Pushing toward the opposite pole", fontsize=10.5)
    ax3.set_ylim(bottom=-0.4)
fig.suptitle("Instruction tuning saturates the fine-tuned trait direction;\n"
             "the opposite pole remains strongly steerable", fontsize=14.5, weight="bold")
fig.savefig(OUT/"fig_ceiling_v3.png", dpi=165, bbox_inches="tight")
print("wrote v3")
