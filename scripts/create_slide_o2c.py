"""Generate a presentation slide comparing Open-to-Close vs Close-to-Close returns
for the 1-day hold pullback-buy strategy across S&P 100 and Nasdaq-100."""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import os

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "analysis")

BG = "#181C20"
CARD = "#23272E"
TEXT = "#E0E0E0"
GRID = "#333840"
DIM = "#888888"
CYAN = "#00E5FF"
GREEN = "#69F0AE"
AMBER = "#FFD740"
WHITE = "#FFFFFF"
MAGENTA = "#FF4081"
BLUE = "#448AFF"


def draw_slide():
    fig = plt.figure(figsize=(20, 11.25), dpi=150)
    fig.patch.set_facecolor(BG)

    # ---- HEADER ----
    fig.text(0.5, 0.96, "Pullback-Buy 1-Day Hold: Open-to-Close vs Close-to-Close",
             ha="center", va="top", fontsize=22, fontweight="bold", color=WHITE)
    fig.text(0.5, 0.925,
             "Entry: buy at close when price pulls back below Day 1 close but holds above Day 1 low  |  "
             "Exit: next day close  |  No stop applied",
             ha="center", va="top", fontsize=10, color=DIM)

    # ---- ROW 1: Two comparison tables side by side ----
    # S&P 100 table
    ax1 = fig.add_axes([0.04, 0.44, 0.44, 0.44])
    ax1.set_facecolor(CARD)
    ax1.axis("off")
    ax1.set_title("S&P 100  (105 Pullback Trades)", fontsize=14,
                   color=CYAN, fontweight="bold", pad=12)

    sp_data = [
        ["", "Open-to-Close", "Close-to-Close"],
        ["Mean Return", "+0.83%", "+0.95%"],
        ["Median Return", "+0.41%", "+0.70%"],
        ["Win Rate", "59.0%", "65.7%"],
        ["Avg Win", "+2.40%", "+2.47%"],
        ["Avg Loss", "-1.44%", "-1.98%"],
        ["Profit Factor", "2.40", "2.39"],
        ["Sharpe (ann)", "4.74", "4.91"],
        ["Cumulative", "+87.0%", "+99.2%"],
    ]

    _draw_table(ax1, sp_data, highlight_col=1)

    # Nasdaq-100 table
    ax2 = fig.add_axes([0.52, 0.44, 0.44, 0.44])
    ax2.set_facecolor(CARD)
    ax2.axis("off")
    ax2.set_title("Nasdaq-100  (158 Pullback Trades)", fontsize=14,
                   color=CYAN, fontweight="bold", pad=12)

    ndx_data = [
        ["", "Open-to-Close", "Close-to-Close"],
        ["Mean Return", "+0.40%", "+0.50%"],
        ["Median Return", "+0.15%", "+0.30%"],
        ["Win Rate", "53.2%", "55.7%"],
        ["Avg Win", "+2.16%", "+2.35%"],
        ["Avg Loss", "-1.60%", "-1.82%"],
        ["Profit Factor", "1.53", "1.63"],
        ["Sharpe (ann)", "2.39", "2.81"],
        ["Cumulative", "+62.6%", "+79.8%"],
    ]

    _draw_table(ax2, ndx_data, highlight_col=1)

    # ---- ROW 2: Bar chart comparison ----
    ax3 = fig.add_axes([0.06, 0.06, 0.4, 0.32])
    ax3.set_facecolor(CARD)

    metrics = ["Mean Ret", "Win Rate", "Profit\nFactor", "Sharpe\n(ann)"]
    sp_o2c = [0.83, 59.0, 2.40, 4.74]
    sp_c2c = [0.95, 65.7, 2.39, 4.91]

    x = np.arange(len(metrics))
    w = 0.3
    bars1 = ax3.bar(x - w / 2, sp_o2c, w, color=MAGENTA, alpha=0.85, label="Open-to-Close")
    bars2 = ax3.bar(x + w / 2, sp_c2c, w, color=CYAN, alpha=0.85, label="Close-to-Close")

    for bar_group, vals in [(bars1, sp_o2c), (bars2, sp_c2c)]:
        for bar, val in zip(bar_group, vals):
            fmt = f"{val:.2f}" if val < 10 else f"{val:.1f}%"
            if val == int(val) and val > 10:
                fmt = f"{val:.1f}%"
            ax3.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                     f"{val:.2f}" if val < 5 else f"{val:.1f}",
                     ha="center", fontsize=8, color=WHITE, fontweight="bold")

    ax3.set_xticks(x)
    ax3.set_xticklabels(metrics, fontsize=9, color=TEXT)
    ax3.set_title("S&P 100", fontsize=12, color=CYAN, fontweight="bold", pad=8)
    ax3.legend(fontsize=8, loc="upper left", facecolor=CARD, edgecolor=GRID, labelcolor=TEXT)
    ax3.tick_params(colors=TEXT, labelsize=8)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    ax3.spines["left"].set_color(GRID)
    ax3.spines["bottom"].set_color(GRID)
    ax3.grid(axis="y", color=GRID, alpha=0.3, linewidth=0.5)

    # Nasdaq bar chart
    ax4 = fig.add_axes([0.54, 0.06, 0.4, 0.32])
    ax4.set_facecolor(CARD)

    ndx_o2c = [0.40, 53.2, 1.53, 2.39]
    ndx_c2c = [0.50, 55.7, 1.63, 2.81]

    bars3 = ax4.bar(x - w / 2, ndx_o2c, w, color=MAGENTA, alpha=0.85, label="Open-to-Close")
    bars4 = ax4.bar(x + w / 2, ndx_c2c, w, color=CYAN, alpha=0.85, label="Close-to-Close")

    for bar_group, vals in [(bars3, ndx_o2c), (bars4, ndx_c2c)]:
        for bar, val in zip(bar_group, vals):
            ax4.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.2,
                     f"{val:.2f}" if val < 5 else f"{val:.1f}",
                     ha="center", fontsize=8, color=WHITE, fontweight="bold")

    ax4.set_xticks(x)
    ax4.set_xticklabels(metrics, fontsize=9, color=TEXT)
    ax4.set_title("Nasdaq-100", fontsize=12, color=CYAN, fontweight="bold", pad=8)
    ax4.legend(fontsize=8, loc="upper left", facecolor=CARD, edgecolor=GRID, labelcolor=TEXT)
    ax4.tick_params(colors=TEXT, labelsize=8)
    ax4.spines["top"].set_visible(False)
    ax4.spines["right"].set_visible(False)
    ax4.spines["left"].set_color(GRID)
    ax4.spines["bottom"].set_color(GRID)
    ax4.grid(axis="y", color=GRID, alpha=0.3, linewidth=0.5)

    # Key insight callout between the bar charts
    fig.text(0.5, 0.395,
             "Edge persists in both O2C and C2C \u2014 not just an overnight gap artifact.  "
             "The intraday session contributes the majority of the return.",
             ha="center", fontsize=10, fontweight="bold", color=GREEN,
             bbox=dict(boxstyle="round,pad=0.4", facecolor=CARD, edgecolor=GREEN, alpha=0.9))

    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, "pullback_o2c_vs_c2c_slide.png")
    fig.savefig(path, dpi=150, facecolor=BG, bbox_inches="tight")
    print(f"Saved: {path}")
    plt.close(fig)


def _draw_table(ax, table_data, highlight_col=1):
    """Draw a formatted table on the given axes."""
    col_positions = [0.03, 0.40, 0.72]

    for row_i, row_data in enumerate(table_data):
        y = 0.92 - row_i * 0.105
        for col_i, cell in enumerate(row_data):
            x_pos = col_positions[col_i]
            if row_i == 0:
                color = AMBER
                weight = "bold"
                size = 10
            elif col_i == 0:
                color = DIM
                weight = "normal"
                size = 10
            else:
                if col_i == highlight_col and row_i > 0:
                    color = WHITE
                    weight = "bold"
                else:
                    color = TEXT
                    weight = "normal"
                size = 11

            ha = "left" if col_i == 0 else "center"
            ax.text(x_pos, y, cell, ha=ha, va="center", fontsize=size,
                    color=color, fontweight=weight, transform=ax.transAxes)

        if row_i == 0:
            ax.plot([0.01, 0.99], [0.88, 0.88], color=GRID, linewidth=0.8,
                    transform=ax.transAxes, clip_on=False)

    # Highlight Sharpe row (row 7 -> y = 0.92 - 7*0.105 = 0.185)
    rect = mpatches.FancyBboxPatch(
        (col_positions[highlight_col] - 0.1, 0.155), 0.2, 0.07,
        boxstyle="round,pad=0.01", facecolor="none",
        edgecolor=AMBER, linewidth=2, transform=ax.transAxes,
    )
    ax.add_patch(rect)


if __name__ == "__main__":
    draw_slide()
