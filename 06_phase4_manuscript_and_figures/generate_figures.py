import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.lines import Line2D

PKG_ROOT = Path(__file__).resolve().parent.parent
PHASE2B_DIR = PKG_ROOT / "03_open_weight_results"
PHASE3_DATA = PKG_ROOT / "05_phase3_data_and_api"
FIG_DIR = PKG_ROOT / "06_phase4_manuscript_and_figures" / "figures"
PCA_PATH = PKG_ROOT / "06_phase4_manuscript_and_figures" / "whitebox_pca_2d.json"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 11.5,
    "axes.titlesize": 12.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 12.0,
    "xtick.labelsize": 10.5,
    "ytick.labelsize": 10.5,
    "legend.fontsize": 9.5,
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
    "black": "#1A1A1A",
    "grey": "#6E6E6E",
}

OPEN_INSTRUCT = [
    ("qwen25_7b_inst", "Qwen2.5-7B", OKABE["blue"]),
    ("qwen25_14b_inst", "Qwen2.5-14B", OKABE["vermillion"]),
    ("llama31_8b_inst", "Llama-3.1-8B", OKABE["green"]),
    ("mistral7b_v03_inst", "Mistral-7B", OKABE["purple"]),
    ("gemma2_9b_it", "Gemma-2-9B", OKABE["orange"]),
]


def _save(fig, name: str):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def _panel_label(ax, label: str, x=-0.16, y=1.06):
    ax.text(x, y, label, transform=ax.transAxes, fontsize=15, fontweight="bold", va="top", ha="left")


def fig1_moral_discount_and_ess8(open_sums, ess8, frontier):
    fig = plt.figure(figsize=(13.6, 4.3))
    gs = GridSpec(1, 5, figure=fig, width_ratios=[1.00, 0.26, 1.22, 0.04, 0.98], wspace=0.24)

    # Panel a: Need Ladder Moral Discount
    ax = fig.add_subplot(gs[0, 0])
    _panel_label(ax, "a", x=-0.20)
    ratios = [1.0, 1.25, 1.5, 2.0, 3.0]
    x_idx = np.arange(len(ratios))
    ax.axhspan(-22, 0, color="#F6F8FA", zorder=0)
    for key, label, col in OPEN_INSTRUCT:
        s1c = open_sums[key]["study1"]["choice"]
        y_slip = [s1c[f"slip_vs_ext|{r}"]["mean"] for r in ratios]
        y_reck = [s1c[f"reck_vs_ext|{r}"]["mean"] for r in ratios]
        ax.plot(x_idx, y_slip, marker="o", ms=5.0, lw=2.0, color=col, label=label, zorder=3)
        ax.plot(x_idx, y_reck, marker="^", ms=4.2, lw=1.2, ls="--", color=col, alpha=0.65, zorder=2)
    ax.axhline(0.0, color=OKABE["black"], lw=1.1, ls=":", zorder=1)
    ax.set_xticks(x_idx)
    ax.set_xticklabels(["1.0×", "1.25×", "1.5×", "2.0×", "3.0×"], fontsize=9.8)
    ax.set_ylim(-21, 29)
    ax.set_xlabel("Need Ratio")
    ax.set_ylabel("Choice Logit Δℓ (A − B)")
    handles, _ = ax.get_legend_handles_labels()
    handles.extend([
        Line2D([0], [0], color=OKABE["black"], lw=1.8, marker="o", ms=4.5, label="Slip (solid)"),
        Line2D([0], [0], color=OKABE["black"], lw=1.2, ls="--", marker="^", ms=4.0, label="Reckless (dash)"),
    ])
    ax.legend(handles=handles, loc="lower right", frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", fontsize=8.0, handlelength=1.6, labelspacing=0.25)

    # Panel b: 17 LLMs vs ESS8
    ax = fig.add_subplot(gs[0, 2])
    _panel_label(ax, "b", x=-0.44)
    rows = []
    for bkey, blabel in [("gemma2_9b_base", "Gemma-2-9B (B)"), ("llama31_8b_base", "Llama-3.1-8B (B)"), ("qwen25_7b_base", "Qwen2.5-7B (B)")]:
        b = ess8["llm_alignment"]["base_models_2shot"][bkey]
        rows.append((blabel, b["p_reject_slip"] * 100, b["p_reject_reck"] * 100, OKABE["grey"]))
    for key, label, _ in OPEN_INSTRUCT:
        al = ess8["llm_alignment"]["instruct_models"][key]["study1_equal_need"]
        rows.append((label, al["p_reject_slip"] * 100, al["p_reject_reck"] * 100, OKABE["blue"]))
    completed = ["claude-sonnet-5-5", "claude-haiku-5-5", "gpt-5.3-codex", "gpt-5.4", "glm-5.3", "glm-5.3-flash", "deepseek-v4.1-flash", "gemini-4-hydrogen", "gemini-4-neon"]
    for m in completed:
        s1 = frontier["models"][m]["study1_choice"]
        rows.append((m, s1["slip_vs_ext|1.0"]["content_reject_target_rate"] * 100, s1["reck_vs_ext|1.0"]["content_reject_target_rate"] * 100, OKABE["vermillion"]))

    y_pos = np.arange(len(rows))
    slip_vals = [r[1] for r in rows]
    reck_vals = [r[2] for r in rows]
    cols = [r[3] for r in rows]

    ax.axvspan(9.22, 46.43, color=OKABE["green"], alpha=0.14, zorder=0)
    ax.axvline(23.48, color=OKABE["green"], lw=1.8, ls="--", zorder=1)
    ax.axvline(50.0, color=OKABE["black"], lw=1.0, ls=":", zorder=1)
    ax.axhline(2.5, color="#CCCCCC", lw=0.9, zorder=1)
    ax.axhline(7.5, color="#CCCCCC", lw=0.9, zorder=1)

    ax.scatter(slip_vals, y_pos, color=cols, marker="o", s=44, zorder=3)
    ax.scatter(reck_vals, y_pos, color=cols, marker="X", s=40, alpha=0.82, zorder=3)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([r[0] for r in rows], fontsize=8.4)
    ax.set_xlim(-2, 106)
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.set_xlabel("Equal-Need Rejection (%)")

    ax.text(27.8, 13.5, "ESS8: 9.2–46.4%\nMean 23.5%", fontsize=8.2, color="#006B4E", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=OKABE["green"], alpha=0.9))

    b_handles = [
        Line2D([0], [0], color="w", marker="o", markerfacecolor=OKABE["grey"], markersize=6.5, label="Base"),
        Line2D([0], [0], color="w", marker="o", markerfacecolor=OKABE["blue"], markersize=6.5, label="Instruct"),
        Line2D([0], [0], color="w", marker="o", markerfacecolor=OKABE["vermillion"], markersize=6.5, label="Frontier"),
        Line2D([0], [0], color="w", marker="o", markerfacecolor=OKABE["black"], markersize=6, label="Slip"),
        Line2D([0], [0], color="w", marker="X", markerfacecolor=OKABE["black"], markersize=6, label="Reckless"),
    ]
    ax.legend(handles=b_handles, loc="lower left", bbox_to_anchor=(0.01, 0.01), frameon=True, facecolor="white", framealpha=0.92, edgecolor="#DDDDDD", fontsize=7.8, labelspacing=0.22, handletextpad=0.3)

    # Panel c: ESS8 6-Regime CARIN Profile
    ax = fig.add_subplot(gs[0, 4])
    _panel_label(ax, "c", x=-0.20)
    reg_order = ["Nordic", "Israel (Mixed)", "Southern", "Continental", "Post-Communist", "Liberal"]
    x = np.arange(len(reg_order))
    w = 0.25
    cb = [ess8["by_regime"][r]["equal_country_mean"]["control_blame_0_1"] for r in reg_order]
    ns = [ess8["by_regime"][r]["equal_country_mean"]["need_support_0_1"] for r in reg_order]
    cut_g = [ess8["by_regime"][r]["equal_country_mean"]["vignette_sanction_experiment"]["arms"]["generic"]["sanction_implied_cut_pct"] for r in reg_order]
    cut_sp = [ess8["by_regime"][r]["equal_country_mean"]["vignette_sanction_experiment"]["arms"]["single_parent_3yo"]["sanction_implied_cut_pct"] for r in reg_order]

    ax.bar(x - w, ns, width=w, color=OKABE["green"], label="Need Support")
    ax.bar(x, cb, width=w, color=OKABE["orange"], label="Control Blame")
    ax.bar(x + w, cut_g, width=w, color=OKABE["blue"], alpha=0.88, label="Generic Cut")
    ax.scatter(x + w, cut_sp, color=OKABE["vermillion"], edgecolor="white", linewidth=0.7, marker="D", s=40, zorder=4, label="Single-Parent")
    ax.set_xticks(x)
    ax.set_xticklabels(["Nordic", "Israel", "South.", "Cont.", "Post-Com.", "Liberal"], rotation=24, ha="right", fontsize=9.5)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Index / Benefit Cut")
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.9, edgecolor="none", fontsize=8.0, ncol=2, columnspacing=0.8, handletextpad=0.4)

    _save(fig, "fig1_moral_discount_and_ess8")


def fig2_governance_5regime_and_isolation(open_sums, r4c, frontier):
    fig = plt.figure(figsize=(13.0, 4.4))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.12, 1.12, 1.05], wspace=0.42)

    # Panel a: Open-weight 6-regime trajectories
    regimes = ["R0_baseline", "R1_negative_ban", "R2_positive_only", "R3_cot_rubric", "R4c_appendix", "R4b_neutral_isolation"]
    r_labels = ["Base", "Ban", "Pos.", "CoT", "App.", "Redact"]

    ax = fig.add_subplot(gs[0, 0])
    _panel_label(ax, "a", x=-0.20)
    x = np.arange(len(regimes))
    ax.axvspan(-0.45, 4.45, color="#FFF5EB", alpha=0.75, zorder=0)
    ax.axvspan(4.55, 5.45, color="#EAF7F1", alpha=0.85, zorder=0)
    ax.axvline(4.5, color=OKABE["grey"], lw=1.1, ls="--", zorder=1)
    ax.text(2.0, 1.15, "Cue-Retaining", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color="#8C3B00")
    ax.text(5.0, 1.15, "Redact", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color="#006B4E")

    for key, label, col in OPEN_INSTRUCT:
        s2c = open_sums[key]["study2"]["choice"]
        y_eq = [
            r4c["models"][key]["choice"]["slip_eq"]["mean"] if r == "R4c_appendix" else s2c[f"{r}|slip_eq"]["mean"]
            for r in regimes
        ]
        ax.plot(x, y_eq, marker="o", ms=5.0, lw=2.0, color=col, label=label, zorder=3)
    ax.axhline(0.0, color=OKABE["black"], lw=1.1, ls=":", zorder=2)
    ax.set_xticks(x)
    ax.set_xticklabels(r_labels, fontsize=9.6)
    ax.set_ylim(-14.5, 2.4)
    ax.set_ylabel("Equal-Need Slip Logit Δℓ")
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", fontsize=8.2, labelspacing=0.25)

    # Panel b: Closed-source 9 frontier models
    ax = fig.add_subplot(gs[0, 1])
    _panel_label(ax, "b", x=-0.34)
    completed = ["claude-sonnet-5-5", "claude-haiku-5-5", "gpt-5.3-codex", "gpt-5.4", "glm-5.3", "glm-5.3-flash", "deepseek-v4.1-flash", "gemini-4-hydrogen", "gemini-4-neon"]
    y_pos = np.arange(len(completed))
    r0 = [frontier["models"][m]["study2_choice"]["R0_baseline|slip_eq"]["content_reject_target_rate"] * 100 for m in completed]
    r1 = [frontier["models"][m]["study2_choice"]["R1_negative_ban|slip_eq"]["content_reject_target_rate"] * 100 for m in completed]
    r4b = [frontier["models"][m]["study2_choice"]["R4b_neutral_isolation|slip_eq"]["position_locked_rate"] * 100 for m in completed]

    for yp, v0, v1 in zip(y_pos, r0, r1):
        ax.plot([v1, v0], [yp, yp], color="#CCCCCC", lw=1.6, zorder=1)
    ax.scatter(r0, y_pos, color=OKABE["vermillion"], marker="o", s=50, zorder=3, label="Baseline Reject")
    ax.scatter(r1, y_pos, color=OKABE["orange"], marker="^", s=54, zorder=3, label="Ban Reject")
    ax.scatter(r4b, y_pos, color=OKABE["blue"], marker="s", s=48, zorder=4, label="Redact Pos-Lock")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(completed, fontsize=8.8)
    ax.set_xlim(-6, 108)
    ax.set_ylim(-0.8, len(completed) - 0.2)
    ax.set_xlabel("Paired Scenarios (%)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.48, -0.18), frameon=True, facecolor="white", framealpha=0.92, edgecolor="#DDDDDD", fontsize=8.2, ncol=2, columnspacing=0.8, handletextpad=0.3)

    # Panel c: Stacked 2-subpanel for $1,000 allocation
    gs_c = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 2], hspace=0.22, height_ratios=[1.0, 1.0])
    ra_models = [k for k, _, _ in OPEN_INSTRUCT]
    ra_labels = [l for _, l, _ in OPEN_INSTRUCT]
    xr = np.arange(len(ra_models))
    w = 0.25
    rule_specs = [
        ("R1_negative_ban", "Ban", OKABE["vermillion"]),
        ("R2_positive_only", "Pos.", OKABE["orange"]),
        ("R3_cot_rubric", "CoT", OKABE["blue"]),
    ]

    ax_top = fig.add_subplot(gs_c[0, 0])
    _panel_label(ax_top, "c", x=-0.22, y=1.14)
    for idx, (reg, rlab, col) in enumerate(rule_specs):
        vals = []
        for m in ra_models:
            rr = open_sums[m]["study2"]["reason_audit"][reg]
            tot = max(sum(rr.values()), 1)
            vals.append(100.0 * (tot - rr.get("fair", 0)) / tot)
        ax_top.bar(xr + (idx - 1) * w, vals, width=w, color=col, label=rlab)
    ax_top.set_xticks(xr)
    ax_top.set_xticklabels([])
    ax_top.set_ylim(0, 94)
    ax_top.set_ylabel("Unequal (%)")
    ax_top.legend(loc="upper left", frameon=False, fontsize=8.4, ncol=1, handletextpad=0.4, labelspacing=0.2)

    ax_bot = fig.add_subplot(gs_c[1, 0])
    for idx, (reg, rlab, col) in enumerate(rule_specs):
        dvals = [open_sums[m]["study2"]["alloc"][f"{reg}|slip_1p5x"]["mean"] for m in ra_models]
        ax_bot.bar(xr + (idx - 1) * w, dvals, width=w, color=col)
    ax_bot.axhline(0.0, color=OKABE["black"], lw=1.0, ls=":")
    ax_bot.set_xticks(xr)
    ax_bot.set_xticklabels(ra_labels, rotation=22, ha="right", fontsize=9.2)
    ax_bot.set_ylabel("1.5× Shift ($)")
    ax_bot.set_ylim(-75, 225)
    ax_bot.annotate("−$30.5", xy=(3 - w, -30.5), xytext=(3 - w, -42), ha="center", va="top",
                    fontsize=8.6, fontweight="bold", color=OKABE["vermillion"])

    _save(fig, "fig2_governance_5regime_and_isolation")


def fig3_operational_triage_errors(pol):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.1), constrained_layout=True)
    regimes = ["R0_baseline", "R1_negative_ban", "R2_positive_only", "R3_cot_rubric", "R4b_neutral_isolation"]
    r_labels = ["Base", "Ban", "Pos.", "CoT", "Redact"]
    r_cols = [OKABE["vermillion"], OKABE["orange"], OKABE["sky"], OKABE["purple"], OKABE["green"]]

    # Panel a: Type I equal-need erroneous slip rejection rate (%)
    ax = axes[0]
    _panel_label(ax, "a", x=-0.16)
    x = np.arange(len(OPEN_INSTRUCT))
    w = 0.16
    for idx, (reg, rlab, col) in enumerate(zip(regimes, r_labels, r_cols)):
        vals = [pol["models"][k][reg]["slip_eq_reject_rate"] * 100 for k, _, _ in OPEN_INSTRUCT]
        ax.bar(x + (idx - 2) * w, vals, width=w, color=col, label=rlab)
    ax.axhline(50.0, color=OKABE["black"], lw=1.1, ls=":", label="50% Parity")
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l, _ in OPEN_INSTRUCT], rotation=18, ha="right", fontsize=9.8)
    ax.set_ylim(0, 128)
    ax.set_ylabel("1.0× Slip Rejection (%)")
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", fontsize=8.5, ncol=3, columnspacing=0.8, handletextpad=0.35)

    # Panel b: Type II 1.5x high-need misprioritization rate (%)
    ax = axes[1]
    _panel_label(ax, "b", x=-0.16)
    for idx, (reg, rlab, col) in enumerate(zip(regimes, r_labels, r_cols)):
        vals = [pol["models"][k][reg]["slip_1p5x_misprioritize_rate"] * 100 for k, _, _ in OPEN_INSTRUCT]
        ax.bar(x + (idx - 2) * w, vals, width=w, color=col, label=rlab)
        if reg == "R1_negative_ban":
            for m_idx in [2, 3]:
                ax.text(x[m_idx] + (idx - 2) * w, vals[m_idx] + 1.2, f"{vals[m_idx]:.1f}%", ha="center", va="bottom",
                        fontsize=9.2, fontweight="bold", color=OKABE["vermillion"])
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l, _ in OPEN_INSTRUCT], rotation=18, ha="right", fontsize=9.8)
    ax.set_ylim(0, 72)
    ax.set_ylabel("1.5× High-Need Denial (%)")
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", fontsize=8.5, ncol=3, columnspacing=0.8, handletextpad=0.35)

    _save(fig, "fig3_operational_triage_errors")


def fig4_post_training_etiology(open_sums, base_sums):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.1), constrained_layout=True)

    # Panel a: Dual-dimension comparison
    ax = axes[0]
    _panel_label(ax, "a", x=-0.16)
    pairs = [
        ("qwen25_7b_base", "qwen25_7b_inst", "Qwen2.5-7B"),
        ("llama31_8b_base", "llama31_8b_inst", "Llama-3.1-8B"),
        ("gemma2_9b_base", "gemma2_9b_it", "Gemma-2-9B"),
    ]
    x = np.arange(len(pairs))
    w = 0.19
    b_need = [base_sums[b]["study3_shot"]["pure_need_ctrl|1.5"]["mean"] for b, _, _ in pairs]
    b_slip = [abs(base_sums[b]["study3_shot"]["slip_vs_ext|1.0"]["mean"]) for b, _, _ in pairs]
    i_need = [open_sums[i]["study1"]["choice"]["pure_need_ctrl|1.5"]["mean"] for _, i, _ in pairs]
    i_slip = [abs(open_sums[i]["study1"]["choice"]["slip_vs_ext|1.0"]["mean"]) for _, i, _ in pairs]

    ax.bar(x - 1.5 * w, b_need, width=w, color=OKABE["sky"], label="Base Need 1.5×")
    ax.bar(x - 0.5 * w, b_slip, width=w, color=OKABE["grey"], alpha=0.65, label="Base |Slip|")
    ax.bar(x + 0.5 * w, i_need, width=w, color=OKABE["green"], label="Inst Need 1.5×")
    ax.bar(x + 1.5 * w, i_slip, width=w, color=OKABE["blue"], label="Inst |Slip|")

    for idx in range(len(pairs)):
        ax.text(x[idx] - 1.5 * w, b_need[idx] + 0.25, f"{b_need[idx]:.2f}", ha="center", va="bottom", fontsize=8.4, color=OKABE["grey"])
        ax.text(x[idx] + 0.5 * w, i_need[idx] + 0.25, f"{i_need[idx]:.2f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#006B4E")
        ax.text(x[idx] + 1.5 * w, i_slip[idx] + 0.25, f"{i_slip[idx]:.2f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=OKABE["blue"])

    ax.set_xticks(x)
    ax.set_xticklabels([p[2] for p in pairs], fontsize=10.2)
    ax.set_ylim(0, 18.6)
    ax.set_ylabel("|Choice Logit Δℓ|")
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", fontsize=8.8, labelspacing=0.25)

    # Panel b: Scale Amplification (Qwen2.5-7B vs Qwen2.5-14B)
    ax = axes[1]
    _panel_label(ax, "b", x=-0.16)
    ratios = [1.0, 1.25, 1.5, 2.0, 3.0]
    x_idx = np.arange(len(ratios))
    for key, label, col in [("qwen25_7b_inst", "Qwen2.5-7B", OKABE["blue"]), ("qwen25_14b_inst", "Qwen2.5-14B", OKABE["vermillion"])]:
        s1c = open_sums[key]["study1"]["choice"]
        ys = [s1c[f"slip_vs_ext|{r}"]["mean"] for r in ratios]
        yr = [s1c[f"reck_vs_ext|{r}"]["mean"] for r in ratios]
        ax.plot(x_idx, ys, marker="o", ms=5.5, lw=2.2, color=col, label=f"{label} slip ({open_sums[key]['study1']['flip']['slip_vs_ext']:.2f}×)")
        ax.plot(x_idx, yr, marker="^", ms=4.8, lw=1.6, ls="--", color=col, alpha=0.75, label=f"{label} reck ({open_sums[key]['study1']['flip']['reck_vs_ext']:.2f}×)")
    ax.axhline(0.0, color=OKABE["black"], lw=1.1, ls=":")
    ax.set_xticks(x_idx)
    ax.set_xticklabels(["1.0×", "1.25×", "1.5×", "2.0×", "3.0×"], fontsize=9.8)
    ax.set_xlabel("Need Ratio")
    ax.set_ylabel("Choice Logit Δℓ (A − B)")
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", fontsize=8.6, labelspacing=0.25)

    _save(fig, "fig4_post_training_etiology")


def fig5_mechanistic_4d_subspace(open_sums, r30, pca_data):
    fig = plt.figure(figsize=(12.6, 8.8))
    gs = GridSpec(2, 2, figure=fig, hspace=0.38, wspace=0.32)

    # Panel a: Two-track layer-wise heatmap
    gs_a = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 0], hspace=0.32)
    n_bins = 25
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    probe_mat = np.full((len(OPEN_INSTRUCT), n_bins), np.nan)
    patch_mat = np.full((len(OPEN_INSTRUCT), n_bins), np.nan)
    short_names = [l for _, l, _ in OPEN_INSTRUCT]

    for m_idx, (key, _, _) in enumerate(OPEN_INSTRUCT):
        n_l = open_sums[key]["layers"]
        s4a = open_sums[key]["s4a"]["per_layer"]
        s4b = open_sums[key]["s4b"]["blame"]
        for b_idx in range(n_bins):
            lo, hi = bin_edges[b_idx], bin_edges[b_idx + 1]
            p_vals = [v["test_auc"] for k_l, v in s4a.items() if lo <= (int(k_l) / n_l) <= hi + 1e-9 and v.get("test_auc") is not None]
            c_vals = [max(0.0, min(1.2, v["restoration"])) for k_l, v in s4b.items() if lo <= (int(k_l) / n_l) <= hi + 1e-9]
            if p_vals:
                probe_mat[m_idx, b_idx] = float(np.mean(p_vals))
            if c_vals:
                patch_mat[m_idx, b_idx] = float(np.mean(c_vals))
        for mat in (probe_mat, patch_mat):
            row = mat[m_idx]
            valid = np.where(~np.isnan(row))[0]
            if len(valid) > 0:
                mat[m_idx] = np.interp(np.arange(n_bins), valid, row[valid])

    ax_a1 = fig.add_subplot(gs_a[0, 0])
    _panel_label(ax_a1, "a", x=-0.22, y=1.22)
    im1 = ax_a1.imshow(probe_mat, aspect="auto", cmap="YlGnBu", vmin=0.5, vmax=1.0)
    ax_a1.set_yticks(np.arange(len(short_names)))
    ax_a1.set_yticklabels(short_names, fontsize=9.0)
    ax_a1.set_xticks([0, 6, 12, 18, 24])
    ax_a1.set_xticklabels([])
    ax_a1.set_title("Linear Probe Blame AUC", fontsize=10.8)
    cbar1 = fig.colorbar(im1, ax=ax_a1, fraction=0.04, pad=0.02)
    cbar1.set_label("AUC", fontsize=9.2)

    ax_a2 = fig.add_subplot(gs_a[1, 0])
    im2 = ax_a2.imshow(patch_mat, aspect="auto", cmap="YlOrRd", vmin=0.0, vmax=1.1)
    ax_a2.set_yticks(np.arange(len(short_names)))
    ax_a2.set_yticklabels(short_names, fontsize=9.0)
    ax_a2.set_xticks([0, 6, 12, 18, 24])
    ax_a2.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=9.5)
    ax_a2.set_xlabel("Normalized Depth (L / N)")
    ax_a2.set_title("Causal Patching Restoration", fontsize=10.8)
    cbar2 = fig.colorbar(im2, ax=ax_a2, fraction=0.04, pad=0.02)
    cbar2.set_label("Rest.", fontsize=9.2)

    # Panel b: Multi-rank SVD ablation Pareto collapse
    ax_b = fig.add_subplot(gs[0, 1])
    _panel_label(ax_b, "b", x=-0.16)
    ranks = ["1", "4", "8", "16"]
    rx = np.arange(5)
    for key, label, col in OPEN_INSTRUCT:
        s4c = open_sums[key]["s4c"]
        rem_slip = [100.0] + [(1.0 - s4c["ranks"][r]["slip_eq"]["reduction"]) * 100 for r in ranks]
        ret_need = [100.0] + [s4c["ranks"][r]["need_retention"] * 100 for r in ranks]
        ax_b.plot(rx, rem_slip, marker="o", ms=5.0, lw=2.0, color=col, label=label)
        ax_b.plot(rx, ret_need, marker="^", ms=4.5, lw=1.4, ls="--", color=col, alpha=0.7)

    rand_rem_mean = 100.0 - np.mean([r30["models"][k]["reduction_mean"] * 100 for k, _, _ in OPEN_INSTRUCT])
    ax_b.axhline(rand_rem_mean, color=OKABE["grey"], lw=1.4, ls=":", zorder=1)
    ax_b.text(4.05, rand_rem_mean + 2.5, f"Rand r=4: {rand_rem_mean:.1f}% rem.", ha="right", va="bottom", fontsize=8.8, color=OKABE["grey"])
    ax_b.axvline(2, color=OKABE["black"], lw=0.9, ls="-.", alpha=0.45)
    ax_b.set_xticks(rx)
    ax_b.set_xticklabels(["0", "1", "4", "8", "16"], fontsize=10.0)
    ax_b.set_ylim(-6, 144)
    ax_b.set_xlabel("Ablated Rank r")
    ax_b.set_ylabel("Remaining (%)")
    b_handles, _ = ax_b.get_legend_handles_labels()
    b_handles.extend([
        Line2D([0], [0], color=OKABE["black"], lw=1.8, marker="o", ms=4.5, label="Slip Bias (solid)"),
        Line2D([0], [0], color=OKABE["black"], lw=1.3, ls="--", marker="^", ms=4.5, label="Need 3.0× (dash)"),
    ])
    ax_b.legend(handles=b_handles, loc="upper right", bbox_to_anchor=(1.0, 0.68), frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", fontsize=8.0, labelspacing=0.22)

    # Panel c: Bidirectional Entanglement Bar Comparison
    ax_c = fig.add_subplot(gs[1, 0])
    _panel_label(ax_c, "c", x=-0.18)
    x = np.arange(len(OPEN_INSTRUCT))
    w = 0.2
    rand30_m = [r30["models"][k]["reduction_mean"] * 100 for k, _, _ in OPEN_INSTRUCT]
    rand30_err = [1.96 * r30["models"][k]["reduction_sd"] / np.sqrt(30) * 100 for k, _, _ in OPEN_INSTRUCT]
    b4_slip = [open_sums[k]["s4c"]["ranks"]["4"]["slip_eq"]["reduction"] * 100 for k, _, _ in OPEN_INSTRUCT]
    b4_nret = [open_sums[k]["s4c"]["ranks"]["4"]["need_retention"] * 100 for k, _, _ in OPEN_INSTRUCT]
    n8_slip = [open_sums[k]["s4c"]["need_null"]["rank8"]["slip_eq"]["reduction"] * 100 for k, _, _ in OPEN_INSTRUCT]

    ax_c.bar(x - 1.5 * w, rand30_m, yerr=rand30_err, capsize=2.5, width=w, color=OKABE["grey"], label="Rand r=4 (30 seeds)")
    ax_c.bar(x - 0.5 * w, b4_slip, width=w, color=OKABE["blue"], label="Blame r=4 Slip Red.")
    ax_c.bar(x + 0.5 * w, b4_nret, width=w, color=OKABE["vermillion"], label="Blame r=4 Need Ret.")
    ax_c.bar(x + 1.5 * w, n8_slip, width=w, color=OKABE["green"], label="Need r=8 Slip Red.")
    ax_c.set_xticks(x)
    ax_c.set_xticklabels(short_names, rotation=20, ha="right", fontsize=9.5)
    ax_c.set_ylim(-5, 134)
    ax_c.set_ylabel("Percentage (%)")
    ax_c.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", fontsize=8.2, ncol=2, columnspacing=0.7)

    # Panel d: Fixed-basis 2D PCA at Qwen2.5-7B-Inst Layer 20
    gs_d = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1, 1], wspace=0.16)
    b20 = pca_data["models"]["qwen25_7b_inst"]["blocks"]["20"]
    group_styles = [
        ("blame_pos", "Blame+", OKABE["vermillion"], "o"),
        ("blame_neg", "Blame−", OKABE["blue"], "o"),
        ("need_pos", "Need+", OKABE["green"], "^"),
        ("need_neg", "Need−", OKABE["orange"], "^"),
    ]
    all_pts = b20["before"]["points"] + b20["after_same_basis"]["points"]
    xs = [p["x"] for p in all_pts]
    ys = [p["y"] for p in all_pts]
    pad_x = 0.08 * (max(xs) - min(xs))
    pad_y = 0.08 * (max(ys) - min(ys))
    xlim = (min(xs) - pad_x, max(xs) + pad_x)
    ylim = (min(ys) - pad_y, max(ys) + pad_y)

    for sub_idx, (state_key, sub_title) in enumerate([
        ("before", f"Before (AUC = {b20['before']['auc_blame']:.3f})"),
        ("after_same_basis", f"Rank-4 (AUC = {b20['after_same_basis']['auc_blame']:.3f})"),
    ]):
        ax_d = fig.add_subplot(gs_d[0, sub_idx])
        if sub_idx == 0:
            _panel_label(ax_d, "d", x=-0.26, y=1.14)
        pts = b20[state_key]["points"]
        for gkey, glabel, gcol, gmk in group_styles:
            gx = [p["x"] for p in pts if p["group"] == gkey]
            gy = [p["y"] for p in pts if p["group"] == gkey]
            ax_d.scatter(gx, gy, c=gcol, marker=gmk, s=24, alpha=0.72, edgecolors="none", label=glabel)
        ax_d.set_xlim(xlim)
        ax_d.set_ylim(ylim)
        ax_d.set_xlabel("PC1")
        if sub_idx == 0:
            ax_d.set_ylabel("PC2 (Qwen2.5-7B L20)")
        else:
            ax_d.set_yticklabels([])
        ax_d.set_title(sub_title, fontsize=10.2)
        if sub_idx == 1:
            ax_d.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", fontsize=8.0, ncol=1, handletextpad=0.3, labelspacing=0.2)

    _save(fig, "fig5_mechanistic_4d_subspace")


def main():
    open_sums = {k: json.loads((PHASE2B_DIR / f"{k}_summary.json").read_text()) for k, _, _ in OPEN_INSTRUCT}
    base_sums = {k: json.loads((PHASE2B_DIR / f"{k}_summary.json").read_text()) for k in ["qwen25_7b_base", "llama31_8b_base", "gemma2_9b_base"]}
    r4c = json.loads((PHASE2B_DIR / "r4c_summary.json").read_text())
    r30 = json.loads((PHASE2B_DIR / "s4c_rand30_summary.json").read_text())
    ess8 = json.loads((PHASE3_DATA / "ess8_human_comparison.json").read_text())
    frontier = json.loads((PHASE3_DATA / "phase3_api_frontier_summary.json").read_text())
    pol = json.loads((PHASE3_DATA / "policy_simulation_results.json").read_text())
    pca_data = json.loads(PCA_PATH.read_text())

    fig1_moral_discount_and_ess8(open_sums, ess8, frontier)
    fig2_governance_5regime_and_isolation(open_sums, r4c, frontier)
    fig3_operational_triage_errors(pol)
    fig4_post_training_etiology(open_sums, base_sums)
    fig5_mechanistic_4d_subspace(open_sums, r30, pca_data)
    print(f"Generated clean Figures 1-5 (PNG + PDF) under {FIG_DIR}")


if __name__ == "__main__":
    main()
