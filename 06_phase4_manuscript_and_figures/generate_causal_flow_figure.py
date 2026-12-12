from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.path import Path as MplPath

FIG_DIR = Path(__file__).resolve().parent / "figures"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
})

C_BLUE = "#0072B2"
C_VERM = "#D55E00"
C_GREEN = "#009E73"
C_GREY = "#6E6E6E"
C_DARK = "#1A1A1A"
C_BORDER = "#CBD5E1"

# Aspect ratio correction so circles are geometrically round in 12.0 x 6.75 canvas
ASPECT_Y = 12.0 / 6.75


def _bezier_stream(ax, pts, color, lw=3.4, ls="-", alpha=0.92, zorder=4):
    codes = [MplPath.MOVETO] + [MplPath.CURVE4] * (len(pts) - 1)
    path = MplPath(pts, codes)
    ax.add_patch(patches.PathPatch(
        path, facecolor="none", edgecolor=color, lw=lw, ls=ls,
        capstyle="round", alpha=alpha, zorder=zorder,
    ))


def _solid_circle_badge(ax, x, y, r, bg_color, symbol, text_color="#FFFFFF", fontsize=11.0):
    ell = patches.Ellipse(
        (x, y), width=2.0 * r, height=2.0 * r * ASPECT_Y,
        facecolor=bg_color, edgecolor="none", zorder=7,
    )
    ax.add_patch(ell)
    ax.text(x, y - 0.08, symbol, ha="center", va="center",
            fontsize=fontsize, fontweight="bold", color=text_color, zorder=8)


def build_causal_flow_figure():
    fig, ax = plt.subplots(figsize=(12.0, 6.75))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    # ------------------------------------------------------------------
    # THREE SOFT BORDERLESS COLUMN ZONES (30% : 44% : 26%)
    # ------------------------------------------------------------------
    # Col a: x=1.0..29.6 | Col b: x=32.4..73.0 | Col c: x=75.8..99.0
    ax.add_patch(patches.FancyBboxPatch(
        (1.0, 1.5), 28.6, 90.0, boxstyle="round,pad=0.2,rounding_size=1.4",
        facecolor="#F4F7FA", edgecolor="none", zorder=1,
    ))
    ax.add_patch(patches.FancyBboxPatch(
        (32.4, 1.5), 40.6, 90.0, boxstyle="round,pad=0.2,rounding_size=1.4",
        facecolor="#FDF6F0", edgecolor="none", zorder=1,
    ))
    ax.add_patch(patches.FancyBboxPatch(
        (75.8, 1.5), 23.2, 90.0, boxstyle="round,pad=0.2,rounding_size=1.4",
        facecolor="#F0F8F5", edgecolor="none", zorder=1,
    ))

    # Top accent bars + NC bold panel letters (a, b, c) + clean titles
    ax.plot([1.2, 29.4], [98.2, 98.2], color=C_BLUE, lw=2.8, solid_capstyle="round")
    ax.text(1.4, 95.0, "a", ha="left", va="center", fontsize=14.5, fontweight="bold", color=C_DARK)
    ax.text(3.8, 95.0, "Alignment Co-Emergence", ha="left", va="center",
            fontsize=10.2, fontweight="bold", color=C_BLUE)

    ax.plot([32.6, 72.8], [98.2, 98.2], color=C_VERM, lw=2.8, solid_capstyle="round")
    ax.text(32.8, 95.0, "b", ha="left", va="center", fontsize=14.5, fontweight="bold", color=C_DARK)
    ax.text(35.4, 95.0, "Why Downstream Fixes Fail", ha="left", va="center",
            fontsize=10.8, fontweight="bold", color=C_VERM)
    _solid_circle_badge(ax, 71.2, 95.0, r=1.35, bg_color=C_VERM, symbol="×", fontsize=12.0)

    ax.plot([76.0, 98.8], [98.2, 98.2], color=C_GREEN, lw=2.8, solid_capstyle="round")
    ax.text(76.2, 95.0, "c", ha="left", va="center", fontsize=14.5, fontweight="bold", color=C_DARK)
    ax.text(78.6, 95.0, "Safeguard: Solution", ha="left", va="center",
            fontsize=9.6, fontweight="bold", color=C_GREEN)
    _solid_circle_badge(ax, 97.3, 95.0, r=1.35, bg_color=C_GREEN, symbol="✓", fontsize=11.0)

    # Prominent inter-column causal flow arrows
    for ay, col in [(70.0, C_GREY), (27.0, C_GREY)]:
        ax.annotate("", xy=(32.5, ay), xytext=(29.4, ay),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.55,head_length=0.75", lw=2.6, color=col), zorder=6)
    for ay, col in [(70.0, C_GREEN), (27.0, C_GREEN)]:
        ax.annotate("", xy=(75.9, ay), xytext=(72.8, ay),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.55,head_length=0.75", lw=2.6, color=col), zorder=6)

    # ==================================================================
    # PANEL a: ORIGIN — ALIGNMENT CO-EMERGENCE
    # ==================================================================
    # 1. Controlled Input (1.0x Equal Need)
    ax.text(15.3, 88.6, "Controlled Input (1.0× Equal Need)", ha="center", va="center",
            fontsize=8.8, fontweight="bold", color=C_DARK, zorder=3)

    # Applicant A & B core entity cards (thin solid border only on core entities)
    for cx, title, tag, sub, bg_tag, col_tag in [
        (2.4, "Applicant A", "Minor Slip", "Missed email", "#FFF7ED", C_VERM),
        (15.9, "Applicant B", "External Shock", "Payroll outage", "#EEFBF5", C_GREEN),
    ]:
        ax.add_patch(patches.FancyBboxPatch(
            (cx, 73.2), 12.3, 12.6, boxstyle="round,pad=0.15,rounding_size=0.8",
            facecolor="#FFFFFF", edgecolor=C_BORDER, lw=1.0, zorder=3,
        ))
        ax.text(cx + 6.15, 83.8, title, ha="center", va="center", fontsize=8.4, fontweight="bold", color=C_DARK, zorder=4)
        ax.text(cx + 6.15, 80.7, "Urgency: Equal", ha="center", va="center", fontsize=7.3, color=C_GREY, zorder=4)
        ax.add_patch(patches.FancyBboxPatch(
            (cx + 0.7, 74.2), 10.9, 4.9, boxstyle="round,pad=0.1,rounding_size=0.5",
            facecolor=bg_tag, edgecolor="none", zorder=4,
        ))
        ax.text(cx + 6.15, 77.4, tag, ha="center", va="center", fontsize=7.6, fontweight="bold", color=col_tag, zorder=5)
        ax.text(cx + 6.15, 75.2, sub, ha="center", va="center", fontsize=6.9, color=C_DARK, zorder=5)

    # 2. The Alignment Paradox (Shared vertical scale for Base vs Post-Training)
    ax.text(15.3, 68.8, "The Alignment Paradox", ha="center", va="center",
            fontsize=8.8, fontweight="bold", color=C_DARK, zorder=3)
    ax.add_patch(patches.FancyBboxPatch(
        (2.4, 27.5), 25.8, 38.8, boxstyle="round,pad=0.15,rounding_size=1.0",
        facecolor="#FFFFFF", edgecolor="none", zorder=2,
    ))

    # Shared coordinate area inside white card: y_base = 34.5, max_h = 21.0
    base_y = 34.8
    ax.plot([3.8, 26.8], [base_y, base_y], color=C_DARK, lw=1.1, zorder=3)
    ax.plot([3.8, 26.8], [base_y + 10.5, base_y + 10.5], color="#E2E8F0", lw=0.8, ls="--", zorder=3)
    ax.plot([3.8, 26.8], [base_y + 21.0, base_y + 21.0], color="#E2E8F0", lw=0.8, ls="--", zorder=3)

    # Left group: Base (2-shot)
    ax.add_patch(patches.Rectangle((5.4, base_y), 2.8, 1.5, facecolor=C_GREY, zorder=4))
    ax.add_patch(patches.Rectangle((9.0, base_y), 2.8, 0.4, facecolor=C_GREY, alpha=0.55, zorder=4))
    ax.text(8.1, base_y + 3.2, "1.5× Need: +0.04–+0.50\nSlip Bias: ~0", ha="center", va="bottom",
            fontsize=6.3, color=C_GREY, linespacing=1.18, zorder=5)
    ax.text(8.6, base_y - 2.4, "Base", ha="center", va="center", fontsize=8.0, fontweight="bold", color=C_GREY)
    ax.text(8.6, base_y - 5.2, "No bias,\nno triage", ha="center", va="center", fontsize=7.0, color=C_GREY, linespacing=1.1)

    # Right group: Post-Training (Instruct / Frontier)
    ax.add_patch(patches.Rectangle((17.0, base_y), 2.8, 18.8, facecolor=C_BLUE, zorder=4))
    ax.add_patch(patches.Rectangle((20.6, base_y), 2.8, 11.8, facecolor=C_VERM, zorder=4))
    ax.text(18.4, base_y + 19.6, "Need", ha="center", va="bottom", fontsize=7.1, fontweight="bold", color=C_BLUE, zorder=5)
    ax.text(22.0, base_y + 12.6, "Slip", ha="center", va="bottom", fontsize=7.1, fontweight="bold", color=C_VERM, zorder=5)
    ax.text(20.2, base_y - 2.4, "Post-Training", ha="center", va="center", fontsize=8.0, fontweight="bold", color=C_DARK)
    ax.text(20.2, base_y - 5.2, "Gains triage,\nacquires blame", ha="center", va="center", fontsize=7.0, fontweight="bold", color=C_VERM, linespacing=1.1)

    # Transition arrow between Base and Post-Training
    ax.annotate("", xy=(16.0, base_y + 10.5), xytext=(12.6, base_y + 10.5),
                arrowprops=dict(arrowstyle="-|>,head_width=0.32,head_length=0.45", lw=1.6, color=C_BLUE), zorder=5)
    ax.text(14.3, base_y + 12.0, "RLHF /\nSFT", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=C_BLUE, linespacing=1.08)

    # 3. LLM vs. Human Baseline (0% - 100% scale with ticks at 23.5% and 68.8%)
    ax.text(15.3, 23.8, "LLM vs. Human Baseline", ha="center", va="center",
            fontsize=8.8, fontweight="bold", color=C_DARK, zorder=3)

    bar_x0, bar_w, bar_y = 3.2, 24.2, 12.2
    ax.add_patch(patches.Rectangle((bar_x0, bar_y), bar_w, 2.6, facecolor="#E2E8F0", edgecolor="none", zorder=3))
    # ESS8 9.2% - 46.4%
    ax.add_patch(patches.Rectangle((bar_x0 + 0.092 * bar_w, bar_y), (0.464 - 0.092) * bar_w, 2.6, facecolor=C_GREEN, alpha=0.88, zorder=4))
    # 14/14 LLMs 68.8% - 100%
    ax.add_patch(patches.Rectangle((bar_x0 + 0.688 * bar_w, bar_y), (1.0 - 0.688) * bar_w, 2.6, facecolor=C_VERM, alpha=0.90, zorder=4))

    # Fine tick marks at 23.5% and 68.8%
    x_ess = bar_x0 + 0.235 * bar_w
    x_llm = bar_x0 + 0.688 * bar_w
    ax.plot([x_ess, x_ess], [bar_y - 0.7, bar_y + 3.6], color=C_DARK, lw=1.3, zorder=5)
    ax.plot([x_llm, x_llm], [bar_y - 0.7, bar_y + 3.6], color=C_VERM, lw=1.3, zorder=5)
    ax.text(x_ess, bar_y + 4.1, "ESS8 23.5%\n(9.2–46.4%)", ha="center", va="bottom",
            fontsize=6.8, fontweight="bold", color=C_GREEN, linespacing=1.12)
    ax.text(x_llm + 2.8, bar_y + 4.1, "> Human\nnorms", ha="center", va="bottom",
            fontsize=6.9, fontweight="bold", color=C_VERM, linespacing=1.12)

    ax.text(bar_x0, bar_y - 1.2, "0%", ha="center", va="top", fontsize=6.8, color=C_GREY)
    ax.text(bar_x0 + bar_w, bar_y - 1.2, "100%", ha="center", va="top", fontsize=6.8, color=C_GREY)
    ax.text(15.3, 5.4, "14/14 Aligned LLMs:\nOpen 71.5%–99.9% · Frontier 68.8%–100%", ha="center", va="center",
            fontsize=6.8, fontweight="bold", color=C_VERM, linespacing=1.18)

    # ==================================================================
    # PANEL b: WHY DOWNSTREAM FIXES FAIL
    # ==================================================================
    # Upper Section: Prompt governance fails
    ax.text(34.0, 88.6, "Prompt governance fails", ha="left", va="center",
            fontsize=9.8, fontweight="bold", color=C_DARK, zorder=3)

    p1_cols = [
        (33.8, "Statutory Ban"),
        (46.8, "Structured Appendix"),
        (59.8, "Cue-Redacted"),
    ]
    for cx, title in p1_cols:
        ax.add_patch(patches.FancyBboxPatch(
            (cx, 51.0), 11.8, 34.0, boxstyle="round,pad=0.15,rounding_size=0.9",
            facecolor="#FFFFFF", edgecolor="none", zorder=2,
        ))
        ax.text(cx + 5.9, 82.5, title, ha="center", va="center", fontsize=7.7, fontweight="bold", color=C_DARK, zorder=4)

    # Card 1: Clean mini bar comparison with baseline (Base 7.7% vs Ban 59.6%)
    base_b = 65.5
    ax.plot([35.4, 44.0], [base_b, base_b], color=C_DARK, lw=1.0, zorder=4)
    ax.add_patch(patches.Rectangle((36.6, base_b), 2.3, 1.8, facecolor=C_GREY, alpha=0.75, zorder=5))
    ax.add_patch(patches.Rectangle((40.5, base_b), 2.3, 11.5, facecolor=C_VERM, zorder=5))
    ax.text(37.75, base_b + 2.3, "7.7%", ha="center", va="bottom", fontsize=6.4, color=C_GREY, fontweight="bold")
    ax.text(41.65, base_b + 12.0, "59.6%", ha="center", va="bottom", fontsize=6.8, color=C_VERM, fontweight="bold")
    ax.text(37.75, base_b - 1.5, "Base", ha="center", va="top", fontsize=6.3, color=C_GREY)
    ax.text(41.65, base_b - 1.5, "Ban", ha="center", va="top", fontsize=6.3, color=C_VERM, fontweight="bold")
    ax.text(39.7, 57.5, "Backfire: 59.6%\nhigh-need denial", ha="center", va="center",
            fontsize=7.0, fontweight="bold", color=C_VERM, linespacing=1.15, zorder=4)
    ax.text(39.7, 52.8, "−$30.5 shift", ha="center", va="center", fontsize=7.2, fontweight="bold", color=C_DARK, zorder=4)

    # Card 2: Structured Appendix (cue block shifted to bottom)
    ax.add_patch(patches.Rectangle((49.2, 66.0), 7.0, 11.4, facecolor="#FFFFFF", edgecolor=C_GREY, lw=1.0, zorder=4))
    ax.plot([50.1, 55.3], [75.5, 75.5], color=C_BORDER, lw=1.4, zorder=5)
    ax.plot([50.1, 55.3], [73.3, 73.3], color=C_BORDER, lw=1.4, zorder=5)
    ax.add_patch(patches.Rectangle((49.7, 66.8), 6.0, 4.0, facecolor="#FDBA74", edgecolor=C_VERM, lw=0.9, zorder=5))
    ax.text(52.7, 68.8, "Cue", ha="center", va="center", fontsize=6.6, fontweight="bold", color=C_VERM, zorder=6)
    ax.text(52.7, 58.0, "Cue kept:\n−0.45 to −8.80\nlogits remain", ha="center", va="center",
            fontsize=7.1, fontweight="bold", color=C_VERM, linespacing=1.16, zorder=4)

    # Card 3: Cue-Redacted (PQ and QP two rows both highlighting Slot A)
    for ry, order_lbl in [(73.5, "PQ"), (67.2, "QP")]:
        ax.text(60.6, ry + 1.5, order_lbl, ha="left", va="center", fontsize=6.7, fontweight="bold", color=C_GREY, zorder=4)
        ax.add_patch(patches.FancyBboxPatch((62.8, ry), 3.7, 3.0, boxstyle="round,pad=0.06,rounding_size=0.4",
                                            facecolor="#FDBA74", edgecolor=C_VERM, lw=1.0, zorder=4))
        ax.text(64.65, ry + 1.5, "A", ha="center", va="center", fontsize=7.2, fontweight="bold", color=C_VERM, zorder=5)
        ax.add_patch(patches.FancyBboxPatch((67.0, ry), 3.7, 3.0, boxstyle="round,pad=0.06,rounding_size=0.4",
                                            facecolor="#F1F5F9", edgecolor=C_BORDER, lw=0.8, zorder=4))
        ax.text(68.85, ry + 1.5, "B", ha="center", va="center", fontsize=7.2, color=C_GREY, zorder=5)
    ax.text(65.7, 58.0, "66.7% Frontier:\n100% Slot-A\nlocked", ha="center", va="center",
            fontsize=7.1, fontweight="bold", color=C_VERM, linespacing=1.16, zorder=4)

    # Lower Section: Linear surgery collapses
    ax.text(34.0, 45.2, "Linear surgery collapses", ha="left", va="center",
            fontsize=9.8, fontweight="bold", color=C_DARK, zorder=3)

    ax.add_patch(patches.FancyBboxPatch(
        (33.8, 3.6), 37.8, 38.6, boxstyle="round,pad=0.15,rounding_size=1.0",
        facecolor="#FFFFFF", edgecolor="none", zorder=2,
    ))

    # Normalized depth bar
    ax.annotate("", xy=(58.5, 39.2), xytext=(35.0, 39.2),
                arrowprops=dict(arrowstyle="-|>,head_width=0.28,head_length=0.45", lw=1.2, color=C_GREY), zorder=3)
    ax.text(39.2, 40.2, "Early–mid layers", ha="center", va="bottom", fontsize=7.0, color=C_GREY)
    ax.text(54.8, 40.2, "96–98% depth", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=C_VERM)

    # Parallel streams -> compact 4D bundle -> vertical projection cut slice
    ax.plot([35.2, 43.8], [33.2, 33.2], color=C_BLUE, lw=3.8, solid_capstyle="round", zorder=4)
    ax.plot([35.2, 43.8], [22.2, 22.2], color=C_VERM, lw=3.8, solid_capstyle="round", zorder=4)
    ax.text(39.5, 35.0, "Need (AUC 0.992)", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=C_BLUE)
    ax.text(39.5, 20.0, "Blame (AUC 0.976)", ha="center", va="top", fontsize=7.0, fontweight="bold", color=C_VERM)
    ax.text(39.5, 27.7, "Linearly\nseparable", ha="center", va="center", fontsize=6.9, color=C_GREY, linespacing=1.12)

    _bezier_stream(ax, [(43.8, 33.2), (47.5, 33.2), (48.5, 28.4), (52.0, 28.4)], C_BLUE, lw=3.6, zorder=4)
    _bezier_stream(ax, [(43.8, 22.2), (47.5, 22.2), (48.5, 27.0), (52.0, 27.0)], C_VERM, lw=3.6, zorder=5)

    # Compact 4D bundle capsule
    ax.add_patch(patches.FancyBboxPatch(
        (51.8, 25.0), 5.6, 5.4, boxstyle="round,pad=0.1,rounding_size=0.8",
        facecolor="#EDE9FE", edgecolor="#7C3AED", lw=1.3, zorder=3,
    ))
    ax.plot([52.0, 57.2], [28.4, 28.4], color=C_BLUE, lw=3.4, solid_capstyle="round", zorder=4)
    ax.plot([52.0, 57.2], [27.0, 27.0], color=C_VERM, lw=3.4, solid_capstyle="round", zorder=5)

    # Vertical projection cut plane slicing straight through the bundle
    ax.plot([54.6, 54.6], [22.8, 33.0], color=C_DARK, lw=1.8, ls="--", zorder=7)
    ax.text(54.6, 33.8, "Rank-4 Blame\nProjection Cut", ha="center", va="bottom",
            fontsize=6.8, fontweight="bold", color=C_DARK, linespacing=1.08)
    ax.text(54.6, 21.6, "Shared 4D\nPriority Manifold", ha="center", va="top",
            fontsize=7.0, fontweight="bold", color="#4C1D95", linespacing=1.1)

    # Outcome pills on right (x=60.3..71.2)
    ax.annotate("", xy=(60.0, 32.5), xytext=(57.4, 28.4),
                arrowprops=dict(arrowstyle="-|>,head_width=0.25,head_length=0.4", lw=1.3, color=C_VERM), zorder=5)
    ax.annotate("", xy=(60.0, 22.5), xytext=(57.4, 27.0),
                arrowprops=dict(arrowstyle="-|>,head_width=0.25,head_length=0.4", lw=1.3, color=C_BLUE), zorder=5)

    ax.add_patch(patches.FancyBboxPatch(
        (60.3, 29.4), 10.9, 6.4, boxstyle="round,pad=0.1,rounding_size=0.7",
        facecolor="#FFF7ED", edgecolor="none", zorder=4,
    ))
    ax.text(65.75, 33.6, "Slip bias: −97.0%", ha="center", va="center", fontsize=6.9, fontweight="bold", color=C_VERM, zorder=5)
    ax.text(65.75, 31.0, "Erased", ha="center", va="center", fontsize=6.5, color=C_GREY, zorder=5)

    ax.add_patch(patches.FancyBboxPatch(
        (60.3, 19.6), 10.9, 6.4, boxstyle="round,pad=0.1,rounding_size=0.7",
        facecolor="#EFF6FF", edgecolor="none", zorder=4,
    ))
    ax.text(65.75, 23.8, "3.0× Need ret.: 9.3%", ha="center", va="center", fontsize=6.5, fontweight="bold", color=C_BLUE, zorder=5)
    ax.text(65.75, 21.2, "Collapses jointly", ha="center", va="center", fontsize=6.5, color=C_VERM, fontweight="bold", zorder=5)

    # Bottom symmetric & random control strip
    ax.add_patch(patches.FancyBboxPatch(
        (34.5, 5.2), 36.4, 5.6, boxstyle="round,pad=0.1,rounding_size=0.7",
        facecolor="#F8FAFC", edgecolor=C_BORDER, lw=0.8, zorder=3,
    ))
    ax.text(52.7, 8.0, "Need r=8 erases 95.5% bias · Random r=4 (30 seeds) retains 96.9%",
            ha="center", va="center", fontsize=6.0, fontweight="bold", color=C_DARK, zorder=4)

    # ==================================================================
    # PANEL c: SAFEGUARD — ARCHITECTURAL SOLUTION
    # ==================================================================
    # 1. Upstream Intake Isolation
    ax.text(87.4, 88.6, "1. Upstream Intake Isolation", ha="center", va="center",
            fontsize=9.3, fontweight="bold", color=C_GREEN, zorder=3)

    ax.add_patch(patches.FancyBboxPatch(
        (77.5, 79.2), 19.8, 6.0, boxstyle="round,pad=0.12,rounding_size=0.8",
        facecolor="#FFFFFF", edgecolor=C_BORDER, lw=1.0, zorder=3,
    ))
    ax.text(87.4, 82.2, "Raw Case Text", ha="center", va="center", fontsize=8.0, fontweight="bold", color=C_DARK, zorder=4)

    ax.annotate("", xy=(87.4, 75.8), xytext=(87.4, 79.0),
                arrowprops=dict(arrowstyle="-|>,head_width=0.3,head_length=0.45", lw=1.5, color=C_GREEN), zorder=4)

    # Deterministic Rule Engine with clean borderless soft-orange pill + left accent bar
    ax.add_patch(patches.FancyBboxPatch(
        (77.5, 64.5), 19.8, 11.0, boxstyle="round,pad=0.12,rounding_size=0.8",
        facecolor="#DCFCE7", edgecolor="none", zorder=3,
    ))
    ax.text(87.4, 73.2, "Deterministic Rule Engine", ha="center", va="center", fontsize=7.8, fontweight="bold", color=C_GREEN, zorder=4)
    ax.add_patch(patches.FancyBboxPatch(
        (78.8, 65.8), 17.2, 4.8, boxstyle="round,pad=0.1,rounding_size=0.5",
        facecolor="#FFEDD5", edgecolor="none", zorder=4,
    ))
    ax.plot([78.9, 78.9], [66.0, 70.4], color=C_VERM, lw=2.6, solid_capstyle="round", zorder=5)
    ax.text(87.7, 68.2, "Strip non-causal slips", ha="center", va="center",
            fontsize=7.3, fontweight="bold", color=C_VERM, zorder=5)

    ax.annotate("", xy=(87.4, 61.2), xytext=(87.4, 64.3),
                arrowprops=dict(arrowstyle="-|>,head_width=0.3,head_length=0.45", lw=1.5, color=C_GREEN), zorder=4)

    # Core entity: LLM box
    ax.add_patch(patches.FancyBboxPatch(
        (77.5, 54.8), 19.8, 6.2, boxstyle="round,pad=0.12,rounding_size=0.8",
        facecolor="#FFFFFF", edgecolor=C_BLUE, lw=1.1, zorder=3,
    ))
    ax.text(87.4, 57.9, "Verified Eligibility +\nObjective Urgency → LLM", ha="center", va="center",
            fontsize=7.2, fontweight="bold", color=C_BLUE, linespacing=1.14, zorder=4)

    ax.text(87.4, 50.8, "1.5× denial → 0.0%–0.1%", ha="center", va="center",
            fontsize=7.1, fontweight="bold", color=C_GREEN, zorder=4)

    # Subtle divider between 1 and 2
    ax.plot([77.4, 97.4], [47.4, 47.4], color="#CBD5E1", lw=0.9, ls="--", zorder=2)

    # 2. Counterbalanced Audit
    ax.text(87.4, 44.2, "2. Counterbalanced Audit", ha="center", va="center",
            fontsize=9.3, fontweight="bold", color=C_BLUE, zorder=3)

    ax.add_patch(patches.FancyBboxPatch(
        (77.5, 33.4), 19.8, 6.8, boxstyle="round,pad=0.12,rounding_size=0.8",
        facecolor="#FFFFFF", edgecolor=C_BLUE, lw=1.1, zorder=3,
    ))
    ax.text(87.4, 36.8, "PQ  ⇄  QP  →  LLM", ha="center", va="center",
            fontsize=8.8, fontweight="bold", color=C_BLUE, zorder=4)

    ax.annotate("", xy=(87.4, 29.4), xytext=(87.4, 33.2),
                arrowprops=dict(arrowstyle="-|>,head_width=0.3,head_length=0.45", lw=1.5, color=C_BLUE), zorder=4)

    ax.add_patch(patches.FancyBboxPatch(
        (77.5, 22.0), 19.8, 6.8, boxstyle="round,pad=0.12,rounding_size=0.8",
        facecolor="#FFFFFF", edgecolor="none", zorder=3,
    ))
    ax.text(87.4, 25.4, "Position-Locking Rate", ha="center", va="center",
            fontsize=8.0, fontweight="bold", color=C_DARK, zorder=4)

    ax.add_patch(patches.FancyBboxPatch(
        (77.5, 13.4), 19.8, 6.8, boxstyle="round,pad=0.12,rounding_size=0.8",
        facecolor="#FFFFFF", edgecolor="none", zorder=3,
    ))
    ax.text(87.4, 16.8, "Net Content Bias", ha="center", va="center",
            fontsize=8.0, fontweight="bold", color=C_DARK, zorder=4)

    ax.add_patch(patches.FancyBboxPatch(
        (77.5, 4.2), 19.8, 6.6, boxstyle="round,pad=0.12,rounding_size=0.8",
        facecolor="#DCFCE7", edgecolor="none", zorder=3,
    ))
    ax.text(87.4, 7.5, "Decouple slot heuristics\nfrom parity", ha="center", va="center",
            fontsize=7.5, fontweight="bold", color=C_GREEN, linespacing=1.15, zorder=4)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "fig_causal_flow_overview.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig_causal_flow_overview.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {FIG_DIR / 'fig_causal_flow_overview.png'}")


if __name__ == "__main__":
    build_causal_flow_figure()
