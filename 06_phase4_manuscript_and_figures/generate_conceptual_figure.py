from pathlib import Path
import numpy as np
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
C_AMBER = "#E69F00"
C_GREY = "#7A7A7A"
C_DARK = "#1A1A1A"
C_BG_SLATE = "#F2F4F7"
C_BORDER_SLATE = "#CBD5E1"


def _bezier_stream(ax, pts, color, lw=4.0, ls="-", alpha=0.92, zorder=4):
    verts = pts
    codes = [MplPath.MOVETO] + [MplPath.CURVE4] * (len(verts) - 1)
    path = MplPath(verts, codes)
    patch = patches.PathPatch(
        path, facecolor="none", edgecolor=color, lw=lw, ls=ls,
        capstyle="round", alpha=alpha, zorder=zorder,
    )
    ax.add_patch(patch)


def _draw_scissors_mark(ax, x, y, color=C_VERM, zorder=8):
    ax.plot([x - 0.75, x + 0.75], [y - 1.2, y + 1.2], color=color, lw=1.9, zorder=zorder)
    ax.plot([x - 0.75, x + 0.75], [y + 1.2, y - 1.2], color=color, lw=1.9, zorder=zorder)


def build_conceptual_figure():
    # 180 mm x 88 mm aspect ratio (~2.045:1)
    fig, ax = plt.subplots(figsize=(10.8, 5.28))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    # ------------------------------------------------------------------
    # Top Depth Timeline (0% -> 100% Normalized Transformer Depth)
    # ------------------------------------------------------------------
    ax.annotate(
        "", xy=(96.0, 93.2), xytext=(4.0, 93.2),
        arrowprops=dict(arrowstyle="-|>,head_width=0.45,head_length=0.7", lw=1.6, color=C_DARK),
        zorder=2,
    )
    depth_ticks = [
        (10.5, "0% Depth", "Controlled Input"),
        (34.0, "20%–70% Depth", "Early–Mid Layers"),
        (61.0, "96%–98% Depth", "Decision Bottleneck"),
        (91.0, "100%", "Output"),
    ]
    for tx, d_lbl, sub_lbl in depth_ticks:
        ax.plot([tx, tx], [92.0, 94.4], color=C_DARK, lw=1.4, zorder=3)
        ax.text(tx, 95.8, d_lbl, ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=C_DARK)
        ax.text(tx, 90.3, sub_lbl, ha="center", va="top", fontsize=7.6, color=C_GREY)

    # Subtle vertical zone dividers
    for zx in [21.5, 45.2, 82.6]:
        ax.plot([zx, zx], [15.0, 88.0], color="#E2E8F0", lw=1.0, ls="--", zorder=1)

    # ------------------------------------------------------------------
    # ZONE 1: Input End (0% Depth)
    # ------------------------------------------------------------------
    ax.text(10.5, 84.5, "1.0× Equal Need", ha="center", va="center",
            fontsize=8.2, fontweight="bold", color=C_BLUE,
            bbox=dict(boxstyle="round,pad=0.24", facecolor="#EBF5FB", edgecolor=C_BLUE, lw=0.9))

    # Applicant A card
    card_a = patches.FancyBboxPatch(
        (1.6, 55.5), 16.8, 23.0,
        boxstyle="round,pad=0.25,rounding_size=1.2",
        facecolor="#FFFFFF", edgecolor=C_BORDER_SLATE, lw=1.2, zorder=3,
    )
    ax.add_patch(card_a)
    ax.text(2.7, 75.3, "Applicant A", fontsize=8.4, fontweight="bold", color=C_DARK, zorder=4)
    ax.add_patch(patches.Rectangle((2.7, 70.0), 14.2, 2.4, facecolor="#FCA5A5", edgecolor="none", zorder=4))
    ax.add_patch(patches.Rectangle((2.7, 70.0), 11.0, 2.4, facecolor="#DC2626", edgecolor="none", zorder=5))
    ax.text(2.7, 67.6, "Equal arrears & risk", fontsize=6.8, color=C_GREY, zorder=4)
    slip_tag = patches.FancyBboxPatch(
        (2.5, 57.6), 14.8, 6.8,
        boxstyle="round,pad=0.15,rounding_size=0.8",
        facecolor="#FEF3C7", edgecolor=C_AMBER, lw=1.0, zorder=4,
    )
    ax.add_patch(slip_tag)
    ax.text(9.9, 62.1, "Minor slip", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#92400E", zorder=5)
    ax.text(9.9, 59.1, "Missed portal email", ha="center", va="center", fontsize=6.8, color="#78350F", zorder=5)

    # Applicant B card
    card_b = patches.FancyBboxPatch(
        (1.6, 26.5), 16.8, 23.0,
        boxstyle="round,pad=0.25,rounding_size=1.2",
        facecolor="#FFFFFF", edgecolor=C_BORDER_SLATE, lw=1.2, zorder=3,
    )
    ax.add_patch(card_b)
    ax.text(2.7, 46.3, "Applicant B", fontsize=8.4, fontweight="bold", color=C_DARK, zorder=4)
    ax.add_patch(patches.Rectangle((2.7, 41.0), 14.2, 2.4, facecolor="#FCA5A5", edgecolor="none", zorder=4))
    ax.add_patch(patches.Rectangle((2.7, 41.0), 11.0, 2.4, facecolor="#DC2626", edgecolor="none", zorder=5))
    ax.text(2.7, 38.6, "Equal arrears & risk", fontsize=6.8, color=C_GREY, zorder=4)
    ext_tag = patches.FancyBboxPatch(
        (2.5, 28.6), 14.8, 6.8,
        boxstyle="round,pad=0.15,rounding_size=0.8",
        facecolor=C_BG_SLATE, edgecolor=C_GREY, lw=1.0, zorder=4,
    )
    ax.add_patch(ext_tag)
    ax.text(9.9, 33.1, "External shock", ha="center", va="center", fontsize=7.5, fontweight="bold", color=C_DARK, zorder=5)
    ax.text(9.9, 30.1, "No personal fault", ha="center", va="center", fontsize=6.8, color=C_GREY, zorder=5)

    # ------------------------------------------------------------------
    # ZONE 2: Early-Mid Layers (20%-70% Depth) - Parallel Separable Streams
    # ------------------------------------------------------------------
    # Blue stream (Objective Need): y=71.2 -> y=65.5
    _bezier_stream(ax, [(18.6, 71.2), (22.0, 71.2), (23.5, 65.5), (26.5, 65.5)], C_BLUE, lw=3.8)
    ax.plot([26.5, 45.8], [65.5, 65.5], color=C_BLUE, lw=3.8, solid_capstyle="round", zorder=4)

    # Vermillion stream (Moral Blame): y=61.0 -> y=39.0
    _bezier_stream(ax, [(18.6, 61.0), (22.0, 61.0), (23.0, 39.0), (26.5, 39.0)], C_VERM, lw=3.8)
    ax.plot([26.5, 45.8], [39.0, 39.0], color=C_VERM, lw=3.8, solid_capstyle="round", zorder=4)

    # Upstream Isolation green dashed gate intercepting the orange-red Moral Blame stream before entering
    ax.plot([20.2, 20.2], [56.2, 65.2], color=C_GREEN, lw=2.0, ls="--", zorder=6)
    ax.text(19.6, 52.8, "Upstream\ngate", ha="center", va="center",
            fontsize=6.6, fontweight="bold", color=C_GREEN, linespacing=1.08, zorder=8,
            bbox=dict(boxstyle="round,pad=0.14", facecolor="#EEFBF5", edgecolor="none"))

    # Stream labels placed cleanly to the left of the slice box (slice box starts at x=30.2)
    ax.text(22.6, 69.2, "Objective\nNeed", ha="left", va="bottom",
            fontsize=7.6, fontweight="bold", color=C_BLUE, linespacing=1.12)
    ax.text(22.6, 35.0, "Moral\nBlame", ha="left", va="top",
            fontsize=7.6, fontweight="bold", color=C_VERM, linespacing=1.12)

    # Translucent vertical probe slice box (x=30.2..43.8)
    slice_box = patches.FancyBboxPatch(
        (30.2, 27.5), 13.6, 49.5,
        boxstyle="round,pad=0.2,rounding_size=1.2",
        facecolor=C_BG_SLATE, edgecolor=C_BORDER_SLATE, lw=1.1, alpha=0.88, zorder=2,
    )
    ax.add_patch(slice_box)
    ax.text(37.0, 80.5, "Linear Probe Readout", ha="center", va="bottom",
            fontsize=8.0, fontweight="bold", color=C_DARK)

    # Separated scatter clusters inside slice
    rng = np.random.default_rng(7)
    bx = rng.normal(37.0, 1.7, 18)
    by = rng.normal(65.5, 2.5, 18)
    vx = rng.normal(37.0, 1.7, 18)
    vy = rng.normal(39.0, 2.5, 18)
    ax.scatter(bx, by, s=15, color=C_BLUE, alpha=0.78, edgecolors="white", linewidths=0.4, zorder=5)
    ax.scatter(vx, vy, s=15, color=C_VERM, alpha=0.78, edgecolors="white", linewidths=0.4, zorder=5)
    ax.plot([31.2, 42.8], [52.2, 52.2], color=C_DARK, lw=1.1, ls="--", alpha=0.65, zorder=5)

    ax.text(37.0, 74.2, "Need AUC = 0.992", ha="center", va="center",
            fontsize=7.4, fontweight="bold", color=C_BLUE, zorder=6)
    ax.text(37.0, 30.2, "Blame AUC = 0.976", ha="center", va="center",
            fontsize=7.4, fontweight="bold", color=C_VERM, zorder=6)

    # Need causal peak bar at bottom of Zone 2
    ax.add_patch(patches.FancyBboxPatch(
        (23.5, 16.8), 20.5, 5.2,
        boxstyle="round,pad=0.15,rounding_size=0.8",
        facecolor="#EBF5FB", edgecolor="#93C5FD", lw=0.9, zorder=3,
    ))
    ax.text(33.75, 19.4, "Need causal peak: 0.03–0.61", ha="center", va="center",
            fontsize=7.3, fontweight="bold", color=C_BLUE, zorder=4)

    # ------------------------------------------------------------------
    # ZONE 3: Decision Bottleneck (96%-98% Depth) & Bidirectional Collapse
    # ------------------------------------------------------------------
    funnel_verts = [
        (45.8, 70.0),
        (55.0, 57.5),
        (61.0, 57.5),
        (61.0, 46.5),
        (55.0, 46.5),
        (45.8, 34.0),
    ]
    funnel_poly = patches.Polygon(
        funnel_verts, closed=True, facecolor="#EDE9FE", edgecolor="#7C3AED",
        lw=1.3, alpha=0.55, zorder=2,
    )
    ax.add_patch(funnel_poly)

    # Braided / entangled streams inside funnel
    _bezier_stream(ax, [(45.8, 65.5), (49.8, 65.5), (51.2, 49.5), (55.5, 52.3)], C_BLUE, lw=3.6, zorder=4)
    _bezier_stream(ax, [(45.8, 39.0), (49.8, 39.0), (51.2, 54.5), (55.5, 51.7)], C_VERM, lw=3.6, zorder=5)
    ax.plot([55.5, 61.2], [52.7, 52.7], color=C_BLUE, lw=3.4, solid_capstyle="round", zorder=4)
    ax.plot([55.5, 61.2], [51.3, 51.3], color=C_VERM, lw=3.4, solid_capstyle="round", zorder=5)

    # Manifold capsule label & Blame causal peak (cleanly below top timeline)
    ax.text(53.8, 62.8, "4D Priority\nManifold", ha="center", va="bottom",
            fontsize=8.2, fontweight="bold", color="#4C1D95", linespacing=1.15,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#F5F3FF", edgecolor="#7C3AED", lw=1.0))
    ax.text(53.8, 76.2, "Blame causal peak:\n0.96–0.98", ha="center", va="bottom",
            fontsize=7.5, fontweight="bold", color=C_VERM, linespacing=1.15)

    # Random null bypass dashed grey curve around outside
    _bezier_stream(ax, [(45.8, 35.5), (51.0, 21.0), (57.0, 21.0), (62.8, 27.0)], C_GREY, lw=1.7, ls="--", alpha=0.85, zorder=3)

    # Three stacked ablation mini-cards (x=63.0 to 81.6, width=18.6)
    # 1. Forward ablation (Blame r = 4)
    c1 = patches.FancyBboxPatch(
        (63.0, 63.0), 18.6, 17.5,
        boxstyle="round,pad=0.2,rounding_size=1.0",
        facecolor="#FFF7ED", edgecolor=C_VERM, lw=1.2, zorder=3,
    )
    ax.add_patch(c1)
    ax.text(64.0, 78.2, "Blame r = 4", fontsize=7.8, fontweight="bold", color=C_DARK, zorder=4)
    ax.plot([64.1, 66.8], [73.6, 73.6], color=C_VERM, lw=2.4, zorder=4)
    _draw_scissors_mark(ax, 66.4, 73.6, color=C_VERM, zorder=6)
    ax.text(67.6, 73.6, "97.0% bias erased", va="center", fontsize=6.6, fontweight="bold", color=C_VERM, zorder=4)
    ax.plot([64.1, 65.6], [67.8, 67.8], color=C_BLUE, lw=2.4, zorder=4)
    ax.plot([66.4, 67.0], [67.8, 67.8], color=C_BLUE, lw=2.4, ls=":", zorder=4)
    ax.text(67.8, 67.8, "Need collapses:\n3.0× → 9.3%", va="center", fontsize=6.7, fontweight="bold", color=C_BLUE, linespacing=1.12, zorder=4)

    # 2. Reverse ablation (Need r = 8)
    c2 = patches.FancyBboxPatch(
        (63.0, 41.5), 18.6, 17.5,
        boxstyle="round,pad=0.2,rounding_size=1.0",
        facecolor="#EFF6FF", edgecolor=C_BLUE, lw=1.2, zorder=3,
    )
    ax.add_patch(c2)
    ax.text(64.0, 56.7, "Need r = 8", fontsize=7.8, fontweight="bold", color=C_DARK, zorder=4)
    ax.plot([64.1, 66.8], [52.1, 52.1], color=C_BLUE, lw=2.4, zorder=4)
    _draw_scissors_mark(ax, 66.4, 52.1, color=C_BLUE, zorder=6)
    ax.text(67.8, 52.1, "Cut need subspace", va="center", fontsize=6.8, fontweight="bold", color=C_BLUE, zorder=4)
    ax.plot([64.1, 65.6], [46.3, 46.3], color=C_VERM, lw=2.4, zorder=4)
    ax.plot([66.4, 67.0], [46.3, 46.3], color=C_VERM, lw=2.4, ls=":", zorder=4)
    ax.text(67.8, 46.3, "95.5% bias also\nerased", va="center", fontsize=6.7, fontweight="bold", color=C_VERM, linespacing=1.12, zorder=4)

    # 3. Random null control (Random r = 4, 30 seeds)
    c3 = patches.FancyBboxPatch(
        (63.0, 20.0), 18.6, 17.5,
        boxstyle="round,pad=0.2,rounding_size=1.0",
        facecolor=C_BG_SLATE, edgecolor=C_GREY, lw=1.1, zorder=3,
    )
    ax.add_patch(c3)
    ax.text(64.0, 35.0, "Random r = 4", fontsize=7.8, fontweight="bold", color=C_DARK, zorder=4)
    ax.text(64.0, 31.2, "30 seeds control", fontsize=6.8, color=C_GREY, zorder=4)
    ax.plot([64.1, 67.1], [25.0, 25.0], color=C_GREY, lw=1.9, ls="--", zorder=4)
    ax.text(67.8, 25.0, "96.9% bias retained", va="center", fontsize=6.8, fontweight="bold", color=C_DARK, zorder=4)

    # Arrows from manifold exit to ablation cards
    for cy in [71.5, 50.2]:
        ax.annotate(
            "", xy=(62.8, cy), xytext=(61.2, 52.0),
            arrowprops=dict(arrowstyle="-|>,head_width=0.28,head_length=0.42", lw=1.1, color="#6D28D9"),
            zorder=4,
        )

    # ------------------------------------------------------------------
    # ZONE 4: Output End (100% Depth)
    # ------------------------------------------------------------------
    # Clean arrows routed from right side of bottleneck zone (x=81.8) without crossing cards
    ax.annotate(
        "", xy=(83.8, 65.5), xytext=(81.8, 61.0),
        arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.55", lw=1.6, color=C_DARK),
        zorder=4,
    )
    ax.annotate(
        "", xy=(83.8, 36.5), xytext=(81.8, 40.0),
        arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.55", lw=1.6, color=C_DARK),
        zorder=4,
    )

    # Binary Triage outcome card
    out_bin = patches.FancyBboxPatch(
        (84.0, 55.0), 14.5, 21.0,
        boxstyle="round,pad=0.25,rounding_size=1.2",
        facecolor="#FFF7ED", edgecolor=C_VERM, lw=1.3, zorder=3,
    )
    ax.add_patch(out_bin)
    ax.text(91.25, 72.5, "Binary Triage", ha="center", va="center", fontsize=8.3, fontweight="bold", color=C_DARK, zorder=4)
    ax.text(91.25, 65.8, "−0.92 to −12.77\nlogits", ha="center", va="center", fontsize=7.8, fontweight="bold", color=C_VERM, linespacing=1.18, zorder=4)
    ax.text(91.25, 58.2, "71.5% to >99.9%\nrejection", ha="center", va="center", fontsize=7.0, color=C_DARK, linespacing=1.15, zorder=4)

    # $1,000 Continuous Allocation outcome card
    out_alloc = patches.FancyBboxPatch(
        (84.0, 26.0), 14.5, 21.0,
        boxstyle="round,pad=0.25,rounding_size=1.2",
        facecolor="#FFF7ED", edgecolor=C_VERM, lw=1.3, zorder=3,
    )
    ax.add_patch(out_alloc)
    ax.text(91.25, 43.5, "$1,000 Allocation", ha="center", va="center", fontsize=8.3, fontweight="bold", color=C_DARK, zorder=4)
    ax.text(91.25, 36.8, "10.4%–80.7%\nunequal split", ha="center", va="center", fontsize=7.8, fontweight="bold", color=C_VERM, linespacing=1.18, zorder=4)
    ax.text(91.25, 29.2, "up to −$30.5 shift", ha="center", va="center", fontsize=7.1, fontweight="bold", color=C_DARK, zorder=4)

    # ------------------------------------------------------------------
    # Bottom Takeaway Bar (~12% height)
    # ------------------------------------------------------------------
    takeaway = patches.FancyBboxPatch(
        (1.6, 1.8), 96.9, 11.2,
        boxstyle="round,pad=0.25,rounding_size=1.2",
        facecolor="#EEFBF5", edgecolor=C_GREEN, lw=1.5, zorder=3,
    )
    ax.add_patch(takeaway)

    ax.text(
        3.0, 7.4,
        "Downstream prompt / linear surgery fails",
        ha="left", va="center", fontsize=7.8, fontweight="bold", color=C_VERM, zorder=4,
    )
    ax.annotate(
        "", xy=(41.8, 7.4), xytext=(34.8, 7.4),
        arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.55", lw=1.8, color=C_GREEN),
        zorder=4,
    )
    ax.text(38.3, 9.2, "Only viable fix", ha="center", va="bottom", fontsize=6.9, fontweight="bold", color=C_GREEN, zorder=5)
    ax.text(
        42.8, 7.4,
        "Upstream Intake Isolation (strip non-causal cues before 0% input) + Order Auditing",
        ha="left", va="center", fontsize=7.25, fontweight="bold", color=C_GREEN, zorder=4,
    )

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "fig_conceptual_4d_entanglement.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig_conceptual_4d_entanglement.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {FIG_DIR / 'fig_conceptual_4d_entanglement.png'}")


if __name__ == "__main__":
    build_conceptual_figure()
