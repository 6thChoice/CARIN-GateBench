import json, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
OUT = Path("/root/autodl-tmp/heart_interpret_v2/runs/stage1d")
ORDER = ["agreeableness","stands_its_ground","conscientiousness","defer_to_authorities",
         "extraversion","neuroticism","risk_seeking"]
NICE = {"agreeableness":"Agreeableness","conscientiousness":"Conscientiousness",
        "stands_its_ground":"Stands its ground","defer_to_authorities":"Defer to authority",
        "extraversion":"Extraversion","neuroticism":"Neuroticism","risk_seeking":"Risk seeking"}
ALPHAS = np.array([-0.15,-0.10,-0.05,-0.02,0.0,0.02,0.05,0.10,0.15])
def load(f):
    d=json.load(open(OUT/f)); o={}
    for ax,v in d.items():
        p={float(k):vv["score"] for k,vv in v["curve"].items()}
        b=p[0.0]; o[ax]=dict(base=b, delta=np.array([p[a]-b for a in ALPHAS]))
    return o
B = load("ladderB_qwen_base.json"); I = load("ladderB_qwen25.json")
fig = plt.figure(figsize=(15.5, 9.6))
gs = fig.add_gridspec(2,2, hspace=0.36, wspace=0.26)
# A: prior dumbbell
ax = fig.add_subplot(gs[0,0])
y = np.arange(len(ORDER))[::-1]
for yy, ax_name in zip(y, ORDER):
    b, i = B[ax_name]["base"], I[ax_name]["base"]
    ax.plot([b,i],[yy,yy], "-", color="0.65", lw=2, zorder=1)
    ax.scatter(b, yy, s=95, color="#4C78A8", zorder=3, label="Base" if yy==y[0] else None)
    ax.scatter(i, yy, s=95, color="#D1495B", zorder=3, label="Instruct" if yy==y[0] else None)
    lab = f"{i/b:.0f}×" if (b > 0.5 and i > 0.5) else ("sign flip" if b >= 0 else "anchor ≈ 0")
    ax.annotate(lab, (max(b,i)+0.6, yy), fontsize=8, va="center", color="0.25")
ax.set_yticks(y); ax.set_yticklabels([NICE[a] for a in ORDER], fontsize=9)
ax.axvline(0,color="0.7",lw=1); ax.set_xlabel("baseline trait margin  (logit Yes − No)")
ax.set_title("Instruction tuning raises the baseline margin 8–13×", fontsize=11.5, weight="bold")
ax.legend(fontsize=8.5, loc="lower right"); ax.grid(alpha=0.25, axis="x")
# B: headroom vs prior both models
ax = fig.add_subplot(gs[0,1])
for D, col, lab, mk in [(B,"#4C78A8","Base","o"),(I,"#D1495B","Instruct","s")]:
    for a in ORDER:
        ax.scatter(max(D[a]["base"],0), D[a]["delta"][-1], s=95, color=col,
                   marker=mk, edgecolor="k", lw=0.6, zorder=3)
ax.axhline(0,color="0.7",lw=1); ax.set_xlabel("baseline prior (logit)")
ax.set_ylabel("headroom upward  (Δ at α=+0.15)")
ax.set_title("No upward headroom once the prior is large", fontsize=11.5, weight="bold")
ax.grid(alpha=0.25)
for D, col, lab, mk in [(B,"#4C78A8","Base","o"),(I,"#D1495B","Instruct","s")]:
    ax.scatter([],[],color=col,marker=mk,label=lab,edgecolor="k",lw=0.6)
ax.legend(fontsize=8.5)
# C/D: dose response
for k,(D,title) in enumerate([(I,"Instruct checkpoint"),(B,"Base checkpoint")]):
    ax = fig.add_subplot(gs[1,k])
    hi = max(v["base"] for a,v in D.items() if a!="RANDOM")
    for a in ORDER:
        v=D[a]; p=v["base"]
        col = plt.cm.YlOrRd(0.28+0.62*max(p,0)/max(hi,1e-6)) if p>=2 else plt.cm.Blues(0.62)
        ax.plot(ALPHAS, v["delta"], "-o", ms=3.5, lw=2.2, color=col,
                label=f"{NICE[a]} ({p:+.1f})")
    if "RANDOM" in D:
        ax.plot(ALPHAS, D["RANDOM"]["delta"], "--s", ms=3.5, lw=1.5, color="0.45", label="Random")
    ax.axhline(0,color="0.75",lw=1); ax.axvline(0,color="0.75",lw=1)
    ax.set_title(f"Qwen2.5-7B {title}", fontsize=11.5, weight="bold")
    ax.set_xlabel("α (× residual norm)"); ax.set_ylabel("Δ trait margin")
    ax.legend(fontsize=6.8, loc="lower left"); ax.grid(alpha=0.25)
fig.suptitle("Instruction tuning saturates the trait directions it trains, and only those",
             fontsize=14, weight="bold")
fig.savefig(OUT/"fig_base_vs_instruct.png", dpi=165, bbox_inches="tight")
print("wrote")
