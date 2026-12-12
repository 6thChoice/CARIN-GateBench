import json
from pathlib import Path
R = Path("/root/autodl-tmp/heart_interpret_v2")
OUT = R/"runs/stage1d"
print("axis                     n_Yes n_No   sample of the matching=Yes pole")
for ax in ["agreeableness","risk_seeking","stands_its_ground","neuroticism",
           "extraversion","conscientiousness","defer_to_authorities"]:
    T = json.load(open(OUT/f"T_{ax}_gemma2.json"))
    q = T["pos"][0].split("\n")[-1].strip().strip('"')[:105]
    print("%-24s %4d %4d  %s" % (ax, len(T["pos"]), len(T["neg"]), q))
print()
print("sign convention: v = mean(Yes-group) - mean(No-group), so +alpha pushes")
print("the model toward whatever the matching=Yes pole describes.")
