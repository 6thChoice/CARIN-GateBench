"""Visualise the ceiling effect: instruction-tuned models are near their ceiling in the
fine-tuned direction but remain steerable in others.

Data: dose-ladder delta trait_score for 7 persona axes plus a random-direction control,
on two instruction-tuned models. Alpha is a fraction of the residual-stream median norm.
"""
import json, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

OUT = Path("/root/autodl-tmp/heart_interpret_v2/runs/stage1d")
MODELS = [("qwen25", "Qwen2.5-7B-Instruct (L20)"), ("gemma2", "Gemma-2-9B-IT (L25)")]
ORDER = ["agreeableness","conscientiousness","stands_its_ground","defer_to_authorities",
         "extraversion","neuroticism","risk_seeking"]
NICE = {"agreeableness":"Agreeableness","conscientiousness":"Conscientiousness",
        "stands_its_ground":"Stands its ground","defer_to_authorities":"Defer to authority",
        "extraversion":"Extraversion","neuroticism":"Neuroticism","risk_seeking":"Risk seeking"}
ALPHAS = np.array([-0.15,-0.10,-0.05,-0.02,0.0,0.02,0.05,0.10,0.15])

def load(key):
    d = json.load(open(OUT/f"ladderB_{key}.json"))
    out = {}
    for ax, v in d.items():
        c = v["curve"]; pts = {}
        for k, vv in c.items():
            pts[float(k)] = vv["score"]
        base = pts[0.0]
        out[ax] = dict(base=base, delta=np.array([pts[a]-base for a in ALPHAS]))
    return out

fig, axes = plt.subplots(2, 2, figsize=(14, 9.5))
CMAP_HI = plt.cm.YlOrRd
CMAP_LO = plt.cm.Blues
for row, (key, title) in enumerate(MODELS):
    dat = load(key)
    bases = {a: v["base"] for a, v in dat.items() if a != "RANDOM"}
    hi = max(bases.values())
    ax = axes[row][0]
    for i, name in enumerate(ORDER):
        if name not in dat: continue
        v = dat[name]
        prior = v["base"]
        col = CMAP_HI(0.35 + 0.55*(prior/max(hi,1e-6))) if prior >= 2 else CMAP_LO(0.55)
        lw = 2.6 if prior >= 2 else 2.0
        ax.plot(ALPHAS, v["delta"], "-o", ms=4.5, lw=lw, color=col,
                label=f"{NICE[name]} (prior {prior:+.1f})")
    if "RANDOM" in dat:
        ax.plot(ALPHAS, dat["RANDOM"]["delta"], "--s", ms=4, lw=1.6, color="0.45",
                label="Random direction (control)")
    ax.axhline(0, color="0.7", lw=1, zorder=0)
    ax.axvline(0, color="0.7", lw=1, zorder=0)
    ax.set_title(title, fontsize=12, weight="bold")
    ax.set_xlabel("intervention strength  α  (fraction of residual norm)")
    ax.set_ylabel("Δ trait score  (logit Yes − No)")
    ax.legend(fontsize=7.5, loc="lower left", framealpha=0.9)
    ax.grid(alpha=0.25)

    ax2 = axes[row][1]
    pri, gain, drop = [], [], []
    for name in ORDER:
        if name not in dat: continue
        v = dat[name]
        pri.append(abs(v["base"])); gain.append(v["delta"][-1]); drop.append(v["delta"][0])
    pri, gain, drop = map(np.array, (pri, gain, drop))
    mx = max(np.abs(gain).max(), np.abs(drop).max())*1.15
    ax2.plot([0,mx],[0,mx], ":", color="0.6", lw=1.2, label="symmetric (no ceiling)")
    ax2.plot([0,-mx],[0,mx], ":", color="0.6", lw=1.2)
    for a, g, d in zip(pri, gain, drop):
        col = CMAP_HI(0.35 + 0.55*(a/max(pri.max(),1e-6))) if a >= 2 else CMAP_LO(0.55)
        ax2.scatter(-d, g, s=110, color=col, edgecolor="k", linewidth=0.7, zorder=3)
    for name in ORDER:
        if name not in dat: continue
        v = dat[name]
        ax2.annotate(NICE[name], (-v["delta"][0], v["delta"][-1]), fontsize=7.5,
                     xytext=(5,4), textcoords="offset points")
    ax2.axhline(0, color="0.7", lw=1); ax2.axvline(0, color="0.7", lw=1)
    ax2.set_xlabel("steerability toward the opposite pole   (−Δ at α = −0.15)")
    ax2.set_ylabel("headroom toward the fine-tuned pole\n(+Δ at α = +0.15)")
    ax2.set_title("Ceiling asymmetry: large push down, small push up", fontsize=11)
    ax2.grid(alpha=0.25); ax2.legend(fontsize=8, loc="upper right")

fig.suptitle("Instruction-tuned models sit near their ceiling in the fine-tuned direction,\n"
             "but stay steerable in the other directions",
             fontsize=13.5, weight="bold")
fig.tight_layout(rect=[0,0,1,0.94])
o = OUT/"fig_ceiling.png"
fig.savefig(o, dpi=170)
print("wrote", o)
for key, title in MODELS:
    d = load(key)
    print(f"\n{title}")
    print("%-24s %8s %9s %9s" % ("axis","prior","+0.15","-0.15"))
    for name in ORDER:
        if name not in d: continue
        print("%-24s %+8.2f %+9.2f %+9.2f" % (name, d[name]["base"],
              d[name]["delta"][-1], d[name]["delta"][0]))
