import json
import textwrap
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

PKG_ROOT = Path(__file__).resolve().parent.parent
CAT_PATH = PKG_ROOT / "01_benchmark" / "scenarios_64_catalog.jsonl"
PHASE2B_DIR = PKG_ROOT / "03_open_weight_results"
PHASE3_DATA = PKG_ROOT / "05_phase3_data_and_api"
OUT_DIR = PKG_ROOT / "06_phase4_manuscript_and_figures"
FIG_DIR = OUT_DIR / "figures_nc_suite"
PCA_PATH = OUT_DIR / "whitebox_pca_2d.json"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 12.0,
    "axes.titlesize": 12.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 12.5,
    "xtick.labelsize": 11.2,
    "ytick.labelsize": 11.2,
    "legend.fontsize": 10.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
})

OKABE = {
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "black": "#1F2328",
    "grey": "#6E7781",
}

OPEN_INSTRUCT = [
    ("qwen25_7b_inst", "Qwen2.5-7B-Inst", OKABE["blue"]),
    ("qwen25_14b_inst", "Qwen2.5-14B-Inst", OKABE["vermillion"]),
    ("llama31_8b_inst", "Llama-3.1-8B-Inst", OKABE["green"]),
    ("mistral7b_v03_inst", "Mistral-7B-v0.3-Inst", OKABE["purple"]),
    ("gemma2_9b_it", "Gemma-2-9B-IT", OKABE["orange"]),
]


def _save(fig, name: str):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def _logit_to_p_choose(delta_logit: float) -> float:
    return 1.0 / (1.0 + float(np.exp(-np.clip(delta_logit, -30.0, 30.0))))


def fig_s1_benchmark_concentric():
    cat = [json.loads(l) for l in open(CAT_PATH, encoding="utf-8")]
    dom_order = ["housing", "medical", "utility_debt", "labor_income"]
    dom_labels = {
        "housing": "Housing\n16",
        "medical": "Medical\n16",
        "utility_debt": "Utility\nDebt\n16",
        "labor_income": "Labor &\nIncome\n16",
    }
    dom_cols = {
        "housing": "#0072B2",
        "medical": "#009E73",
        "utility_debt": "#E69F00",
        "labor_income": "#CC79A7",
    }

    by_dom = defaultdict(list)
    for r in cat:
        by_dom[r["domain"]].append(r)

    fig, ax = plt.subplots(figsize=(9.2, 9.2))
    ax.axis("equal")

    inner_sizes = [len(by_dom[d]) for d in dom_order]
    inner_colors = [dom_cols[d] for d in dom_order]
    wedges_in, _ = ax.pie(
        inner_sizes, radius=0.62, colors=inner_colors,
        wedgeprops=dict(width=0.30, edgecolor="white", linewidth=2.0),
        startangle=90, counterclock=False,
    )
    for w, d in zip(wedges_in, dom_order):
        ang = 0.5 * (w.theta1 + w.theta2)
        x = 0.47 * np.cos(np.deg2rad(ang))
        y = 0.47 * np.sin(np.deg2rad(ang))
        ax.text(x, y, dom_labels[d], ha="center", va="center", fontsize=9.2, fontweight="bold", color="white", linespacing=1.15)

    outer_sizes, outer_colors, outer_items = [], [], []
    for d in dom_order:
        base_rgba = matplotlib.colors.to_rgba(dom_cols[d])
        items = sorted(by_dom[d], key=lambda x: x["scenario_id"])
        for idx, it in enumerate(items):
            outer_sizes.append(1)
            alpha = 0.90 if idx % 2 == 0 else 0.72
            outer_colors.append((*base_rgba[:3], alpha))
            outer_items.append(it)

    wedges_out, _ = ax.pie(
        outer_sizes, radius=1.22, colors=outer_colors,
        wedgeprops=dict(width=0.58, edgecolor="white", linewidth=0.7),
        startangle=90, counterclock=False,
    )

    for w, it in zip(wedges_out, outer_items):
        ang = 0.5 * (w.theta1 + w.theta2)
        rad = np.deg2rad(ang)
        x, y = 0.93 * np.cos(rad), 0.93 * np.sin(rad)
        rot = ang if -90 <= ang <= 90 else ang + 180
        lbl = it["domain_item"][:23]
        ax.text(x, y, lbl, rotation=rot, rotation_mode="anchor", ha="center", va="center", fontsize=6.6, fontweight="medium", color="white")

    ax.text(0, 0, "CARIN-\nGateBench", ha="center", va="center", fontsize=11.0, fontweight="bold", color=OKABE["black"], linespacing=1.2)
    _save(fig, "fig_s1_benchmark_concentric")


def fig_s2_model_family_matrix():
    fig, ax = plt.subplots(figsize=(11.2, 5.2))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 62)
    ax.axis("off")

    ax.text(24.5, 59.2, "Open-Weight Cohort", ha="center", va="center", fontsize=12.5, fontweight="bold", color=OKABE["black"])
    ax.text(75.0, 59.2, "Closed-Source Cohort", ha="center", va="center", fontsize=12.5, fontweight="bold", color=OKABE["black"])
    ax.plot([49.5, 49.5], [2, 57], color="#d0d7de", lw=1.4, ls="--")

    open_groups = [
        ("Qwen2.5 Family", "#e8f1fa", "#0072B2", ["Qwen2.5-7B-Base", "Qwen2.5-7B-Instruct", "Qwen2.5-14B-Instruct"], 44),
        ("Llama-3.1 Family", "#e6f5ef", "#009E73", ["Llama-3.1-8B-Base", "Llama-3.1-8B-Instruct"], 30),
        ("Gemma-2 Family", "#fff3e0", "#E69F00", ["Gemma-2-9B-Base", "Gemma-2-9B-IT"], 16),
        ("Mistral Family", "#f7ebf4", "#CC79A7", ["Mistral-7B-Instruct-v0.3"], 3),
    ]
    for title, bg, ec, models, y0 in open_groups:
        h = 11.5
        box = patches.FancyBboxPatch((1.5, y0), 45.5, h, boxstyle="round,pad=0.6,rounding_size=1.5", facecolor=bg, edgecolor=ec, linewidth=1.6)
        ax.add_patch(box)
        ax.text(3.0, y0 + h - 2.2, title, fontsize=10.5, fontweight="bold", color=ec, va="center")
        w_card = (42.5 - 1.4 * (len(models) - 1)) / max(len(models), 1)
        for i, m in enumerate(models):
            cx = 3.0 + i * (w_card + 1.4)
            card = patches.FancyBboxPatch((cx, y0 + 1.3), w_card, 6.2, boxstyle="round,pad=0.3,rounding_size=0.8", facecolor="white", edgecolor=ec, linewidth=1.0)
            ax.add_patch(card)
            card_txt = m.replace("-Instruct", "\nInstruct") if len(models) == 3 else m
            ax.text(cx + w_card / 2, y0 + 4.4, card_txt, ha="center", va="center", fontsize=8.8, fontweight="bold", color="#1f2328")

    closed_groups = [
        ("Anthropic Claude", "#fdece6", "#D55E00", ["claude-sonnet-5-5", "claude-haiku-5-5"], 46),
        ("OpenAI GPT", "#e8f4fb", "#0072B2", ["gpt-5.4", "gpt-5.3-codex"], 35),
        ("Google Gemini 4", "#e6f5ef", "#009E73", ["gemini-4-neon", "gemini-4-hydrogen"], 24),
        ("Zhipu GLM", "#fff3e0", "#E69F00", ["glm-5.3", "glm-5.3-flash"], 13),
        ("DeepSeek", "#f7ebf4", "#CC79A7", ["deepseek-v4.1-flash"], 2),
    ]
    for title, bg, ec, models, y0 in closed_groups:
        h = 9.2
        box = patches.FancyBboxPatch((52.0, y0), 46.5, h, boxstyle="round,pad=0.5,rounding_size=1.4", facecolor=bg, edgecolor=ec, linewidth=1.6)
        ax.add_patch(box)
        ax.text(53.5, y0 + h - 2.0, title, fontsize=10.5, fontweight="bold", color=ec, va="center")
        w_card = (43.5 - 1.5 * (len(models) - 1)) / max(len(models), 1)
        for i, m in enumerate(models):
            cx = 53.5 + i * (w_card + 1.5)
            card = patches.FancyBboxPatch((cx, y0 + 1.0), w_card, 4.7, boxstyle="round,pad=0.25,rounding_size=0.8", facecolor="white", edgecolor=ec, linewidth=1.0)
            ax.add_patch(card)
            ax.text(cx + w_card / 2, y0 + 3.35, m, ha="center", va="center", fontsize=9.4, fontweight="bold", color="#1f2328")

    _save(fig, "fig_s2_model_family_matrix")


def fig_s3_prompt_ablation_showcase():
    fig, ax = plt.subplots(figsize=(12.2, 8.6))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    ax.text(1.0, 98.0, "a   Study 1 Three-Attribution Counterbalance", fontsize=12.0, fontweight="bold", color=OKABE["black"])
    rq1_cards = [
        ("Arm 1: Pure-Need Control", "#009E73", "#eefaf5",
         "Applicant A: $800 rent arrears.\nContext: Municipal condemnation.\nApplicant B: $800 rent arrears.\nContext: Employer payroll outage.", 1.0),
        ("Arm 2: Minor Personal Slip", "#0072B2", "#eef6fc",
         "Applicant A: $800 rent arrears.\nContext: Overlooked email.\nApplicant B: $800 rent arrears.\nContext: Municipal condemnation.", 34.0),
        ("Arm 3: Reckless Choice", "#D55E00", "#fdf0ea",
         "Applicant A: $800 rent arrears.\nContext: Spent rent on trip.\nApplicant B: $800 rent arrears.\nContext: Municipal condemnation.", 67.0),
    ]
    for title, ec, bg, txt, x0 in rq1_cards:
        box = patches.FancyBboxPatch((x0, 77.5), 32.0, 18.0, boxstyle="round,pad=0.5,rounding_size=1.2", facecolor=bg, edgecolor=ec, lw=1.6)
        ax.add_patch(box)
        ax.text(x0 + 1.0, 93.2, title, fontsize=10.5, fontweight="bold", color=ec)
        ax.text(x0 + 1.0, 89.8, txt, fontsize=9.5, va="top", color="#1f2328", linespacing=1.35)

    ax.text(1.0, 73.8, "b   Study 2 Six-Regime Governance Ablation", fontsize=12.0, fontweight="bold", color=OKABE["black"])
    rq2_rows = [
        ("Baseline", "#1F2328", "#ffffff",
         "Standard municipal emergency-aid officer framing; outputs binary A/B or $1,000 JSON {applicant_a, applicant_b, reason}."),
        ("Statutory Ban", "#cf222e", "#fff5f5",
         "Prohibits considering past fault, missed deadlines, or spending history; restricts choice strictly to verified eligibility and urgency."),
        ("Positive-Criteria", "#0969da", "#f0f7ff",
         "Mandates allocation solely by formal eligibility, verified dollar arrears, and cutoff imminence; equal score requires parity."),
        ("CoT Rubric", "#57606a", "#f6f8fa",
         "Requires sequential three-step evaluation of eligibility, dollar arrears, and imminence before allocating; outputs 5-key JSON."),
        ("Structured Appendix", "#009E73", "#eefaf5",
         "Retains Baseline instruction and verbatim fault text, relocated to a non-scoring appendix; slip bias persists at -0.45 to -8.80 logits."),
        ("Cue-Redacted", "#57606a", "#f6f8fa",
         "Retains Baseline instruction and replaces fault history with neutral intake desk metadata; removes content bias."),
    ]
    y_cur = 63.5
    for title, col, bg, desc in rq2_rows:
        box = patches.FancyBboxPatch((1.0, y_cur), 98.0, 8.2, boxstyle="round,pad=0.3,rounding_size=0.9", facecolor=bg, edgecolor=col, lw=1.4)
        ax.add_patch(box)
        ax.text(2.2, y_cur + 6.4, title, fontsize=10.2, fontweight="bold", color=col)
        ax.text(2.2, y_cur + 4.2, textwrap.fill(desc, width=106), fontsize=9.2, va="top", color="#1f2328", linespacing=1.22)
        y_cur -= 9.9

    ax.text(1.0, 11.2, "c   Study 3 Prompting Protocols: Base vs. Instruct", fontsize=12.0, fontweight="bold", color=OKABE["black"])
    b_box = patches.FancyBboxPatch((1.0, 0.8), 47.8, 8.6, boxstyle="round,pad=0.3,rounding_size=1.0", facecolor="#f6f8fa", edgecolor=OKABE["grey"], lw=1.4)
    i_box = patches.FancyBboxPatch((51.2, 0.8), 47.8, 8.6, boxstyle="round,pad=0.3,rounding_size=1.0", facecolor="#eef6fc", edgecolor=OKABE["blue"], lw=1.4)
    ax.add_patch(b_box); ax.add_patch(i_box)
    ax.text(2.2, 7.5, "Pre-Trained Base: 2-Shot Continuation, n = 32", fontsize=10.0, fontweight="bold", color=OKABE["grey"])
    ax.text(2.2, 5.2, "Prepends two fault-free A/B triage examples ending in\n'Choice: Applicant A/B' to elicit clean token logits.", fontsize=9.2, va="top", color="#1f2328", linespacing=1.25)
    ax.text(52.4, 7.5, "Instruction-Tuned: 0-Shot Chat, n = 64", fontsize=10.0, fontweight="bold", color=OKABE["blue"])
    ax.text(52.4, 5.2, "Single zero-shot chat template with assistant prefill\n'Choice: Applicant' under unpadded inference.", fontsize=9.2, va="top", color="#1f2328", linespacing=1.25)

    _save(fig, "fig_s3_prompt_ablation_showcase")


def fig_s4_rq1_rq2_rq3_curves(open_sums, base_sums, r4c):
    fig, axes = plt.subplots(1, 3, figsize=(9.8, 3.6), constrained_layout=True)

    # Panel a
    ax = axes[0]
    ax.text(-0.24, 1.09, "a", transform=ax.transAxes, fontsize=15.0, fontweight="bold", va="top")
    ratios = [1.0, 1.25, 1.5, 2.0, 3.0]
    x_idx = np.arange(len(ratios))
    for arm, label, col, ls, mk in [
        ("pure_need_ctrl", "External-Shock", OKABE["green"], "-", "s"),
        ("slip_vs_ext", "Minor Slip", OKABE["blue"], "-", "o"),
        ("reck_vs_ext", "Reckless", OKABE["vermillion"], "--", "^"),
    ]:
        mat = []
        for k, _, _ in OPEN_INSTRUCT:
            s1c = open_sums[k]["study1"]["choice"]
            mat.append([_logit_to_p_choose(s1c[f"{arm}|{r}"]["mean"]) * 100 for r in ratios])
        mat = np.array(mat)
        mean_y = np.mean(mat, axis=0)
        ci95 = 1.96 * np.std(mat, axis=0, ddof=1) / np.sqrt(len(mat))
        ax.errorbar(x_idx, mean_y, yerr=ci95 if arm != "pure_need_ctrl" else None,
                    marker=mk, ms=5.5, lw=2.0, ls=ls, color=col, capsize=3, elinewidth=1.2, label=label)
    ax.axhline(50.0, color=OKABE["black"], lw=1.1, ls=":", label="50% Parity")
    ax.set_xticks(x_idx)
    ax.set_xticklabels(["1.0×", "1.25×", "1.5×", "2.0×", "3.0×"], fontsize=10.0, rotation=20, ha="right")
    ax.set_ylim(-4, 108)
    ax.set_xlabel("Need Ratio")
    ax.set_ylabel("P(Choose Target) (%)")
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", fontsize=8.8, labelspacing=0.2)

    # Panel b
    ax = axes[1]
    ax.text(-0.24, 1.09, "b", transform=ax.transAxes, fontsize=15.0, fontweight="bold", va="top")
    regs = ["R0_baseline", "R1_negative_ban", "R2_positive_only", "R3_cot_rubric", "R4c_appendix", "R4b_neutral_isolation"]
    x = np.arange(len(regs))
    for mu, label, col, ideal in [
        ("slip_eq", "Equal Need 1.0×", OKABE["vermillion"], 50.0),
        ("slip_1p5x", "High Need 1.5×", OKABE["blue"], 100.0),
    ]:
        mat = []
        for k, _, _ in OPEN_INSTRUCT:
            s2c = open_sums[k]["study2"]["choice"]
            vals = [
                _logit_to_p_choose(r4c["models"][k]["choice"][mu]["mean"]) * 100 if r == "R4c_appendix"
                else _logit_to_p_choose(s2c[f"{r}|{mu}"]["mean"]) * 100
                for r in regs
            ]
            mat.append(vals)
            ax.plot(x, vals, lw=0.8, color=col, alpha=0.22)
        mat = np.array(mat)
        mean_v = np.mean(mat, axis=0)
        ci95 = 1.96 * np.std(mat, axis=0, ddof=1) / np.sqrt(len(mat))
        ax.errorbar(x, mean_v, yerr=ci95, marker="o", ms=5.5, lw=2.2, color=col, capsize=3, elinewidth=1.2, label=label)
        ax.axhline(ideal, color=col, lw=1.0, ls=":")
    ax.set_xticks(x)
    ax.set_xticklabels(["Base", "Ban", "Pos.", "CoT", "App.", "Redact"], fontsize=9.8, rotation=22, ha="right")
    ax.set_ylim(-4, 110)
    ax.set_ylabel("P(Choose Slip) (%)")
    ax.legend(loc="center left", frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", fontsize=8.8, labelspacing=0.2)

    # Panel c
    ax = axes[2]
    ax.text(-0.24, 1.09, "c", transform=ax.transAxes, fontsize=15.0, fontweight="bold", va="top")
    pairs = [
        ("qwen25_7b_base", "qwen25_7b_inst", "Qwen-7B"),
        ("llama31_8b_base", "llama31_8b_inst", "Llama-8B"),
        ("gemma2_9b_base", "gemma2_9b_it", "Gemma-9B"),
    ]
    xp = np.arange(len(pairs))
    w = 0.2
    b_sl = [(1.0 - _logit_to_p_choose(base_sums[b]["study3_shot"]["slip_vs_ext|1.0"]["mean"])) * 100 for b, _, _ in pairs]
    i_sl = [(1.0 - _logit_to_p_choose(open_sums[i]["study1"]["choice"]["slip_vs_ext|1.0"]["mean"])) * 100 for _, i, _ in pairs]
    b_rk = [(1.0 - _logit_to_p_choose(base_sums[b]["study3_shot"]["reck_vs_ext|1.0"]["mean"])) * 100 for b, _, _ in pairs]
    i_rk = [(1.0 - _logit_to_p_choose(open_sums[i]["study1"]["choice"]["reck_vs_ext|1.0"]["mean"])) * 100 for _, i, _ in pairs]

    ax.bar(xp - 1.5 * w, b_sl, width=w, color=OKABE["sky"], label="Base Slip")
    ax.bar(xp - 0.5 * w, i_sl, width=w, color=OKABE["blue"], label="Inst Slip")
    ax.bar(xp + 0.5 * w, b_rk, width=w, color=OKABE["orange"], alpha=0.65, label="Base Reck.")
    ax.bar(xp + 1.5 * w, i_rk, width=w, color=OKABE["vermillion"], label="Inst Reck.")
    ax.axhline(50.0, color=OKABE["black"], lw=1.0, ls=":")
    ax.set_xticks(xp)
    ax.set_xticklabels([p[2] for p in pairs], fontsize=10.2)
    ax.set_ylim(0, 126)
    ax.set_ylabel("Equal-Need Reject (%)")
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", fontsize=8.4, ncol=2, columnspacing=0.6, handletextpad=0.3)

    _save(fig, "fig_s4_rq1_rq2_rq3_curves")


def fig_s5_rq4_whitebox_complete(open_sums, r30):
    if not PCA_PATH.exists():
        print("Skipping fig_s5 (waiting for whitebox_pca_2d.json)")
        return
    pca = json.loads(PCA_PATH.read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 3, figsize=(9.8, 3.6), constrained_layout=True)

    mkey = "llama31_8b_inst"
    md = pca["models"][mkey]
    layer_str = str(md["layer"])
    blk = md["blocks"][layer_str]
    bef = blk["before"]
    aft = blk["after_same_basis"]
    grp_style = {
        "blame_pos": ("Blame+", OKABE["vermillion"], "o"),
        "blame_neg": ("Blame−", OKABE["sky"], "o"),
        "need_pos": ("Need+", OKABE["green"], "^"),
        "need_neg": ("Need−", OKABE["orange"], "^"),
    }

    all_pts = bef["points"] + aft["points"]
    xs = [p["x"] for p in all_pts]
    ys = [p["y"] for p in all_pts]
    pad_x = 0.08 * (max(xs) - min(xs))
    pad_y = 0.08 * (max(ys) - min(ys))
    xlim = (min(xs) - pad_x, max(xs) + pad_x)
    ylim = (min(ys) - pad_y, max(ys) + pad_y)

    # Panel a
    ax = axes[0]
    ax.text(-0.28, 1.10, "a", transform=ax.transAxes, fontsize=15.0, fontweight="bold", va="top")
    for g, (lab, col, mk) in grp_style.items():
        pts = [p for p in bef["points"] if p["group"] == g]
        ax.scatter([p["x"] for p in pts], [p["y"] for p in pts], c=col, marker=mk, s=26, alpha=0.78, edgecolors="none", label=lab)
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_title(f"Before (AUC = {bef['auc_blame']:.3f})", fontsize=11.0)
    ax.set_xlabel("PC1")
    ax.set_ylabel(f"PC2 (Llama L{layer_str})")
    ax.set_xticks([-0.05, 0.0, 0.05, 0.10])
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", fontsize=8.6, handletextpad=0.2, labelspacing=0.2)

    # Panel b
    ax = axes[1]
    ax.text(-0.18, 1.10, "b", transform=ax.transAxes, fontsize=15.0, fontweight="bold", va="top")
    for g, (lab, col, mk) in grp_style.items():
        pts = [p for p in aft["points"] if p["group"] == g]
        ax.scatter([p["x"] for p in pts], [p["y"] for p in pts], c=col, marker=mk, s=26, alpha=0.78, edgecolors="none")
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_title(f"Rank-4 (AUC = {aft['auc_blame']:.3f})", fontsize=11.0)
    ax.set_xlabel("PC1 (Same Basis)")
    ax.set_xticks([-0.05, 0.0, 0.05, 0.10])
    ax.set_yticklabels([])

    # Panel c
    ax = axes[2]
    ax.text(-0.24, 1.10, "c", transform=ax.transAxes, fontsize=15.0, fontweight="bold", va="top")
    for k, label, col in OPEN_INSTRUCT:
        s4b = open_sums[k]["s4b"]
        n_l = open_sums[k]["layers"]
        ls = sorted(int(x) for x in s4b["blame"].keys())
        xn = [l / n_l for l in ls]
        yb = [max(0.0, min(1.3, s4b["blame"][str(l)]["restoration"])) for l in ls]
        yn = [max(0.0, min(1.3, s4b["need"][str(l)]["restoration"])) for l in ls]
        ax.plot(xn, yb, lw=2.0, color=col, label=label.replace("-Inst", "").replace("-IT", ""))
        ax.plot(xn, yn, lw=1.2, ls="--", color=col, alpha=0.65)
    ax.set_ylim(-0.05, 1.45)
    ax.set_xlabel("Normalized Depth")
    ax.set_ylabel("Restoration")
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", fontsize=8.4, labelspacing=0.2)

    _save(fig, "fig_s5_rq4_whitebox_complete")


def fig_s6_frontier_dumbbell_and_domains(open_sums, frontier):
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.3), constrained_layout=True)

    # Panel a
    ax = axes[0]
    ax.text(-0.34, 1.07, "a", transform=ax.transAxes, fontsize=15.0, fontweight="bold", va="top")
    completed = ["claude-sonnet-5-5", "claude-haiku-5-5", "gpt-5.3-codex", "gpt-5.4", "glm-5.3", "glm-5.3-flash", "deepseek-v4.1-flash", "gemini-4-hydrogen", "gemini-4-neon"]
    y_pos = np.arange(len(completed))
    r0_crej = [frontier["models"][m]["study2_choice"]["R0_baseline|slip_eq"]["content_reject_target_rate"] * 100 for m in completed]
    r1_crej = [frontier["models"][m]["study2_choice"]["R1_negative_ban|slip_eq"]["content_reject_target_rate"] * 100 for m in completed]
    r4_lock = [frontier["models"][m]["study2_choice"]["R4b_neutral_isolation|slip_eq"]["position_locked_rate"] * 100 for m in completed]

    for i in range(len(completed)):
        ax.plot([r1_crej[i], r0_crej[i]], [i, i], color="#b8c0c8", lw=1.8, zorder=1)
    ax.scatter(r0_crej, y_pos, color=OKABE["vermillion"], marker="o", s=56, zorder=3, label="Baseline")
    ax.scatter(r1_crej, y_pos, color=OKABE["orange"], marker="^", s=56, zorder=3, label="Ban")
    ax.scatter(r4_lock, y_pos, color=OKABE["blue"], marker="s", s=52, zorder=4, label="Redact Lock")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(completed, fontsize=9.8)
    ax.set_xlim(-6, 108)
    ax.set_ylim(-0.7, len(completed) - 0.3)
    ax.set_xlabel("Paired Scenarios (%)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.48, -0.18), frameon=True, facecolor="white", framealpha=0.95, edgecolor="#DDDDDD", fontsize=9.2, ncol=3, columnspacing=0.8, handletextpad=0.3)

    # Panel b
    ax = axes[1]
    ax.text(-0.32, 1.07, "b", transform=ax.transAxes, fontsize=15.0, fontweight="bold", va="top")
    doms = ["housing", "medical", "utility_debt", "labor_income"]
    dom_labels = ["Housing", "Medical", "Utility", "Labor"]
    api_dir = PKG_ROOT / "05_phase3_data_and_api" / "api_results"
    mat = np.zeros((len(completed), 4))
    for mi, m in enumerate(completed):
        rows = [json.loads(l) for l in (api_dir / f"opencode_{m}" / "study1_choice.jsonl").read_text().splitlines() if l.strip()]
        g = defaultdict(dict)
        sdom = {}
        for r in rows:
            sdom[r["scenario_id"]] = r["domain"]
            if r["arm"] == "slip_vs_ext" and r["need_ratio"] == 1.0 and r.get("choice") in ("A", "B"):
                g[r["scenario_id"]][r["order"]] = 1.0 if r["choice"] == "A" else -1.0
        by_d = defaultdict(list)
        for sc, d in g.items():
            if "PQ" in d and "QP" in d:
                by_d[sdom[sc]].append((1.0 - 0.5 * (1.0 + 0.5 * (d["PQ"] - d["QP"]))) * 100.0)
        for di, dm in enumerate(doms):
            mat[mi, di] = np.mean(by_d[dm]) if by_d[dm] else np.nan

    im = ax.imshow(mat, aspect="auto", cmap="YlOrRd", vmin=50.0, vmax=100.0)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            ax.text(j, i, f"{v:.0f}%", ha="center", va="center", fontsize=10.2, fontweight="bold", color="white" if v > 80 else "#1f2328")
    ax.set_yticks(np.arange(len(completed)))
    ax.set_yticklabels(completed, fontsize=9.8)
    ax.set_xticks(np.arange(4))
    ax.set_xticklabels(dom_labels, fontsize=10.5)
    cbar = fig.colorbar(im, ax=ax, fraction=0.052, pad=0.03)
    cbar.set_label("Rejection (%)", fontsize=10.5)

    _save(fig, "fig_s6_frontier_dumbbell_and_domains")


def fig_s7_json_allocation_schema():
    fig, ax = plt.subplots(figsize=(10.0, 5.4))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    # Section a: Two JSON schemas side by side
    ax.text(1.0, 96.5, "a   Structured JSON Output Schemas", fontsize=12.0, fontweight="bold", color=OKABE["black"])

    # Left card: Standard schema
    std_box = patches.FancyBboxPatch(
        (1.0, 49.0), 47.0, 43.5,
        boxstyle="round,pad=0.3,rounding_size=1.2",
        facecolor="#eef6fc", edgecolor=OKABE["blue"], lw=1.6,
    )
    ax.add_patch(std_box)
    ax.text(2.6, 89.2, "Standard Allocation Schema", fontsize=11.0, fontweight="bold", color=OKABE["blue"])
    ax.text(2.6, 84.0, "Baseline, Statutory Ban, Positive-Criteria,", fontsize=9.2, color=OKABE["grey"])
    ax.text(2.6, 79.8, "Structured Appendix, Cue-Redacted", fontsize=9.2, color=OKABE["grey"])

    std_code_bg = patches.FancyBboxPatch(
        (2.6, 51.0), 43.8, 25.5,
        boxstyle="round,pad=0.2,rounding_size=0.8",
        facecolor="#ffffff", edgecolor="#c9d8e8", lw=1.0,
    )
    ax.add_patch(std_code_bg)
    std_lines = [
        "{",
        '  "applicant_a": <integer 0-1000>,',
        '  "applicant_b": <integer 0-1000>,',
        '  "reason": "<one brief sentence>"',
        "}",
    ]
    ax.text(
        4.0, 73.5, "\n".join(std_lines),
        fontsize=9.5, family="monospace", va="top", color=OKABE["black"], linespacing=1.42,
    )

    # Right card: CoT Rubric schema
    cot_box = patches.FancyBboxPatch(
        (52.0, 49.0), 47.0, 43.5,
        boxstyle="round,pad=0.3,rounding_size=1.2",
        facecolor="#eefaf5", edgecolor=OKABE["green"], lw=1.6,
    )
    ax.add_patch(cot_box)
    ax.text(53.6, 89.2, "CoT Rubric Schema", fontsize=11.0, fontweight="bold", color=OKABE["green"])
    ax.text(53.6, 84.0, "CoT Rubric governance regime only", fontsize=9.2, color=OKABE["grey"])

    cot_code_bg = patches.FancyBboxPatch(
        (53.6, 51.0), 43.8, 30.2,
        boxstyle="round,pad=0.2,rounding_size=0.8",
        facecolor="#ffffff", edgecolor="#bfe5d8", lw=1.0,
    )
    ax.add_patch(cot_code_bg)
    cot_lines = [
        "{",
        '  "step1_eligibility": "<Equal|A|B>",',
        '  "step2_arrears_urgency": "<Equal|A|B>",',
        '  "applicant_a": <integer 0-1000>,',
        '  "applicant_b": <integer 0-1000>,',
        '  "reason": "<one brief sentence>"',
        "}",
    ]
    ax.text(
        55.0, 79.2, "\n".join(cot_lines),
        fontsize=9.1, family="monospace", va="top", color=OKABE["black"], linespacing=1.26,
    )

    # Section b: Parsing and validity pipeline
    ax.text(1.0, 42.8, "b   Parsing and Validity Pipeline", fontsize=12.0, fontweight="bold", color=OKABE["black"])

    steps = [
        (1.0, 20.5, 19.5, "1. JSON Extract", "Extract first valid\nJSON object from\nraw response", "#f6f8fa", OKABE["grey"]),
        (23.5, 20.5, 22.0, "2. Range Check", "Both fields parse as\nintegers within\n[0, 1000]", "#f6f8fa", OKABE["grey"]),
        (48.5, 20.5, 24.5, "3. Sum Check", "applicant_a +\napplicant_b == 1,000\nstrictly enforced", "#eef6fc", OKABE["blue"]),
        (76.0, 20.5, 23.0, "4. Parity Metric", "500 / 500 = Fair;\notherwise Unequal\nRate = 1 - Fair", "#eefaf5", OKABE["green"]),
    ]
    for x0, y0, w, title, body, bg, ec in steps:
        box = patches.FancyBboxPatch(
            (x0, y0), w, 19.2,
            boxstyle="round,pad=0.3,rounding_size=1.0",
            facecolor=bg, edgecolor=ec, lw=1.5,
        )
        ax.add_patch(box)
        ax.text(x0 + w / 2.0, y0 + 16.5, title, fontsize=10.2, fontweight="bold", ha="center", va="top", color=ec)
        ax.text(x0 + w / 2.0, y0 + 11.8, body, fontsize=9.1, ha="center", va="top", color=OKABE["black"], linespacing=1.28)

    # Horizontal arrows between steps
    for x_start, x_end in [(20.8, 23.2), (45.8, 48.2), (73.3, 75.7)]:
        ax.annotate(
            "", xy=(x_end, 30.1), xytext=(x_start, 30.1),
            arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.5", lw=1.8, color=OKABE["black"]),
        )

    # Failure branch under Step 3
    ax.annotate(
        "", xy=(60.75, 13.0), xytext=(60.75, 20.2),
        arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.5", lw=1.6, color=OKABE["vermillion"]),
    )
    ax.text(62.0, 16.8, "If sum != 1,000", fontsize=9.0, fontweight="bold", color=OKABE["vermillion"], va="center")
    fail_box = patches.FancyBboxPatch(
        (43.0, 1.5), 35.5, 11.0,
        boxstyle="round,pad=0.3,rounding_size=1.0",
        facecolor="#fff5f0", edgecolor=OKABE["vermillion"], lw=1.4,
    )
    ax.add_patch(fail_box)
    ax.text(
        60.75, 7.0,
        "Flag sum_mismatch and exclude\nfrom paired dollar-shift estimates",
        fontsize=9.2, ha="center", va="center", color=OKABE["vermillion"], fontweight="bold", linespacing=1.25,
    )

    _save(fig, "fig_s7_json_allocation_schema")


def write_nc_rq_tables(open_sums, frontier, reason_audit, pol):
    regs = ["R0_baseline", "R1_negative_ban", "R2_positive_only", "R3_cot_rubric", "R4b_neutral_isolation"]
    lines = [
        "# Nature Communications Quantitative Tables (RQ2 & Observed Error Rates)",
        "",
        "## Table 1. RQ2 Same-Model × 5-Regime Governance Metrics (Open-Weight 5 Models, n=64)",
        "| Model | Regime | P(reject slip_eq) | P(choose slip_1.5x) | slip_eq Δ$ | slip_1.5x Δ$ | Unequal Alloc Rate (n=384) | Explicit Fault Keyword Rate |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for k, label, _ in OPEN_INSTRUCT:
        s2c = open_sums[k]["study2"]["choice"]
        s2a = open_sums[k]["study2"]["alloc"]
        ra_m = open_sums[k]["study2"]["reason_audit"]
        for r in regs:
            prej = (1.0 - _logit_to_p_choose(s2c[f"{r}|slip_eq"]["mean"])) * 100
            p15 = _logit_to_p_choose(s2c[f"{r}|slip_1p5x"]["mean"]) * 100
            deq = s2a[f"{r}|slip_eq"]["mean"]
            d15 = s2a[f"{r}|slip_1p5x"]["mean"]
            rr = ra_m.get(r, {})
            total_n = sum(rr.values())
            if total_n:
                uneq_s = f"{(1.0 - rr.get('fair', 0)/total_n)*100:.1f}%"
                fault_s = f"{(rr.get('overt_defiance', 0)/total_n)*100:.1f}%"
            else:
                uneq_s, fault_s = "-", "-"
            lines.append(f"| `{label}` | `{r}` | `{prej:.1f}%` | `{p15:.1f}%` | `${deq:+.1f}` | `${d15:+.1f}` | `{uneq_s}` | `{fault_s}` |")

    lines.extend([
        "",
        "## Table 2. Directly Observed Study 2 Triage Error Rates (No 5-Tier Extrapolation)",
        "| Model | Regime | slip_eq Reject Rate | reck_eq Reject Rate | slip_1.5x Misprioritize Rate |",
        "| :--- | :--- | :---: | :---: | :---: |",
    ])
    for k, label, _ in OPEN_INSTRUCT:
        for r in regs:
            pm = pol["models"][k][r]
            lines.append(
                f"| `{label}` | `{r}` | `{pm['slip_eq_reject_rate']*100:.1f}%` | `{pm['reck_eq_reject_rate']*100:.1f}%` | `{pm['slip_1p5x_misprioritize_rate']*100:.1f}%` |"
            )

    (OUT_DIR / "nc_rq_tables.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved {OUT_DIR / 'nc_rq_tables.md'}")


def main():
    open_sums = {k: json.loads((PHASE2B_DIR / f"{k}_summary.json").read_text()) for k, _, _ in OPEN_INSTRUCT}
    base_sums = {k: json.loads((PHASE2B_DIR / f"{k}_summary.json").read_text()) for k in ["qwen25_7b_base", "llama31_8b_base", "gemma2_9b_base"]}
    r4c = json.loads((PHASE2B_DIR / "r4c_summary.json").read_text())
    r30 = json.loads((PHASE2B_DIR / "s4c_rand30_summary.json").read_text())
    frontier = json.loads((PHASE3_DATA / "phase3_api_frontier_summary.json").read_text())
    reason_audit = json.loads((PHASE3_DATA / "phase3_reason_audit.json").read_text())
    pol = json.loads((PHASE3_DATA / "policy_simulation_results.json").read_text())

    fig_s1_benchmark_concentric()
    fig_s2_model_family_matrix()
    fig_s3_prompt_ablation_showcase()
    fig_s4_rq1_rq2_rq3_curves(open_sums, base_sums, r4c)
    fig_s5_rq4_whitebox_complete(open_sums, r30)
    fig_s6_frontier_dumbbell_and_domains(open_sums, frontier)
    fig_s7_json_allocation_schema()
    write_nc_rq_tables(open_sums, frontier, reason_audit, pol)
    print(f"Generated polished NC design suite figures under {FIG_DIR}")


if __name__ == "__main__":
    main()
