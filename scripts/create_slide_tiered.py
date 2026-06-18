"""Generate a presentation slide comparing uniform vs tiered threshold strategy."""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import os

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "analysis_sp500")

BG = "#181C20"
CARD = "#23272E"
TEXT = "#E0E0E0"
GRID = "#333840"
DIM = "#888888"
CYAN = "#00E5FF"
GREEN = "#69F0AE"
AMBER = "#FFD740"
RED = "#FF5252"
WHITE = "#FFFFFF"
MAGENTA = "#FF4081"


def draw_slide():
    fig = plt.figure(figsize=(20, 11.25), dpi=150)
    fig.patch.set_facecolor(BG)

    # ---- HEADER ----
    fig.text(0.5, 0.96, "Tiered Thresholds: Fewer Trades, Better Edge",
             ha="center", va="top", fontsize=22, fontweight="bold", color=WHITE)
    fig.text(0.5, 0.925,
             "S&P 500  |  Mega/Large: Gap >3%, Vol >1.5x  |  Mid/Small: Gap >5%, Vol >2x  |  1-Day Hold + 1 ATR Stop",
             ha="center", va="top", fontsize=11, color=DIM)

    # ---- ROW 1: Before/After stat cards ----
    card_y = 0.76
    card_h = 0.12
    card_w = 0.2

    cards = [
        {"x": 0.04, "title": "SHARPE RATIO", "old": "2.02", "new": "2.52",
         "delta": "+0.50", "color": GREEN},
        {"x": 0.26, "title": "WIN RATE", "old": "55.3%", "new": "58.2%",
         "delta": "+2.9%", "color": GREEN},
        {"x": 0.48, "title": "PROFIT FACTOR", "old": "1.42", "new": "1.54",
         "delta": "+0.12", "color": GREEN},
        {"x": 0.70, "title": "CUMULATIVE", "old": "+132.9%", "new": "+138.5%",
         "delta": "+5.6%", "color": GREEN},
    ]

    for c in cards:
        rect = mpatches.FancyBboxPatch(
            (c["x"], card_y), card_w, card_h,
            boxstyle="round,pad=0.01", facecolor=CARD,
            edgecolor=c["color"], linewidth=2, transform=fig.transFigure,
        )
        fig.patches.append(rect)
        fig.text(c["x"] + card_w / 2, card_y + card_h - 0.012, c["title"],
                 ha="center", va="top", fontsize=9, fontweight="bold", color=c["color"])
        fig.text(c["x"] + card_w / 2, card_y + card_h / 2 + 0.005, c["new"],
                 ha="center", va="center", fontsize=24, fontweight="bold", color=WHITE)
        fig.text(c["x"] + card_w / 2, card_y + 0.028,
                 f"was {c['old']}  (\u2191 {c['delta']})",
                 ha="center", va="center", fontsize=8, color=DIM)

    # Trades card (separate — shows reduction)
    tr_x = 0.04
    tr_rect = mpatches.FancyBboxPatch(
        (0.92 - 0.02, card_y), 0.08, card_h,
        boxstyle="round,pad=0.01", facecolor=CARD,
        edgecolor=AMBER, linewidth=2, transform=fig.transFigure,
    )
    fig.patches.append(tr_rect)
    fig.text(0.94, card_y + card_h - 0.012, "TRADES",
             ha="center", va="top", fontsize=9, fontweight="bold", color=AMBER)
    fig.text(0.94, card_y + card_h / 2 + 0.005, "306",
             ha="center", va="center", fontsize=24, fontweight="bold", color=WHITE)
    fig.text(0.94, card_y + 0.028, "was 387 (-21%)",
             ha="center", va="center", fontsize=8, color=DIM)

    # ---- ROW 2 LEFT: Comparison bar chart ----
    ax1 = fig.add_axes([0.06, 0.32, 0.42, 0.36])
    ax1.set_facecolor(CARD)

    metrics = ["Win Rate\n(%)", "Sharpe\nRatio", "Profit\nFactor", "Mean Ret\n(\u00d710)"]
    old_vals = [55.3, 2.02, 1.42, 3.4]  # mean ret x10 for scale
    new_vals = [58.2, 2.52, 1.54, 4.5]

    x = np.arange(len(metrics))
    w = 0.3
    bars_old = ax1.bar(x - w / 2, old_vals, w, color=DIM, alpha=0.6, label="Uniform (387 trades)")
    bars_new = ax1.bar(x + w / 2, new_vals, w, color=GREEN, alpha=0.85, label="Tiered (306 trades)")

    for bar, v in zip(bars_old, old_vals):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.3,
                 f"{v:.1f}" if v != 3.4 else f"{v/10:.2f}%",
                 ha="center", fontsize=8, color=DIM, fontweight="bold")
    for bar, v in zip(bars_new, new_vals):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.3,
                 f"{v:.1f}" if v != 4.5 else f"{v/10:.2f}%",
                 ha="center", fontsize=8, color=GREEN, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(metrics, fontsize=9, color=TEXT)
    ax1.set_title("Uniform vs Tiered Thresholds (1-Day Hold)",
                  fontsize=11, color=TEXT, fontweight="bold", pad=10)
    ax1.legend(fontsize=9, loc="upper right", facecolor=CARD, edgecolor=GRID, labelcolor=TEXT)
    ax1.set_ylim(0, max(max(old_vals), max(new_vals)) + 5)
    ax1.tick_params(colors=TEXT, labelsize=8)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.spines["left"].set_color(GRID)
    ax1.spines["bottom"].set_color(GRID)
    ax1.grid(axis="y", color=GRID, alpha=0.4, linewidth=0.5)

    # ---- ROW 2 RIGHT: Full comparison table ----
    ax2 = fig.add_axes([0.55, 0.32, 0.42, 0.36])
    ax2.set_facecolor(CARD)
    ax2.axis("off")

    ax2.set_title("Full Performance Comparison (1-Day Hold)",
                  fontsize=12, color=TEXT, fontweight="bold", pad=12)

    table_data = [
        ["", "Uniform", "Tiered", "Change"],
        ["Thresholds", "Gap>3% Vol>1.5x", "See below", ""],
        ["Trades", "387", "306", "-21%"],
        ["Win Rate", "55.3%", "58.2%", "+2.9%"],
        ["Mean Return", "+0.34%", "+0.45%", "+0.11%"],
        ["Avg Win", "+2.10%", "+2.22%", "+0.12%"],
        ["Avg Loss", "-1.84%", "-2.00%", "-0.16%"],
        ["Profit Factor", "1.42", "1.54", "+0.12"],
        ["Sharpe Ratio", "2.02", "2.52", "+0.50"],
        ["Cumulative", "+132.9%", "+138.5%", "+5.6%"],
        ["Stopped Out", "11.4%", "10.8%", "-0.6%"],
    ]

    col_x = [0.02, 0.26, 0.52, 0.80]
    for ri, row_data in enumerate(table_data):
        y = 0.94 - ri * 0.08
        for ci, cell in enumerate(row_data):
            if ri == 0:
                color = CYAN
                weight = "bold"
                size = 10
            elif ci == 0:
                color = DIM
                weight = "normal"
                size = 9
            elif ci == 1:
                color = TEXT
                weight = "normal"
                size = 9
            elif ci == 2:
                color = WHITE
                weight = "bold"
                size = 10
            else:
                # Change column — green for improvements
                if cell.startswith("+") or cell.startswith("-0.6"):
                    color = GREEN
                elif cell.startswith("-"):
                    color = AMBER
                else:
                    color = TEXT
                weight = "bold"
                size = 9

            ha = "left" if ci == 0 else "center"
            ax2.text(col_x[ci], y, cell, ha=ha, va="center", fontsize=size,
                     color=color, fontweight=weight, transform=ax2.transAxes)

        if ri == 0:
            ax2.plot([0.01, 0.99], [0.89, 0.89], color=GRID, linewidth=0.8,
                     transform=ax2.transAxes, clip_on=False)

    # ---- ROW 3 LEFT: Tier breakdown ----
    tier_x = 0.06
    tier_y = 0.04
    tier_w = 0.42
    tier_h = 0.22
    rect_tier = mpatches.FancyBboxPatch(
        (tier_x, tier_y), tier_w, tier_h,
        boxstyle="round,pad=0.01", facecolor=CARD,
        edgecolor=CYAN, linewidth=2, transform=fig.transFigure,
    )
    fig.patches.append(rect_tier)

    fig.text(tier_x + 0.015, tier_y + tier_h - 0.015, "TIERED FILTER RULES",
             va="top", fontsize=11, fontweight="bold", color=CYAN)

    tier_lines = [
        (GREEN, "Mega (>$200B):", "Gap >3%, Vol >1.5x", "69 trades, Sharpe 4.22"),
        (CYAN, "Large ($50-200B):", "Gap >3%, Vol >1.5x", "121 trades, Sharpe 1.50"),
        (AMBER, "Mid ($15-50B):", "Gap >5%, Vol >2.0x", "91 trades, Sharpe 2.09"),
        (RED, "Small (<$15B):", "Gap >5%, Vol >2.0x", "25 trades, Sharpe 3.64"),
    ]

    for i, (color, label, rule, stats) in enumerate(tier_lines):
        y_pos = tier_y + tier_h - 0.055 - i * 0.042
        fig.text(tier_x + 0.015, y_pos, label, fontsize=9, fontweight="bold", color=color)
        fig.text(tier_x + 0.155, y_pos, rule, fontsize=9, color=WHITE)
        fig.text(tier_x + 0.155, y_pos - 0.018, stats, fontsize=8, color=DIM)

    # ---- ROW 3 RIGHT: Key insight ----
    ins_x = 0.55
    ins_y = 0.04
    ins_w = 0.42
    ins_h = 0.22
    rect_ins = mpatches.FancyBboxPatch(
        (ins_x, ins_y), ins_w, ins_h,
        boxstyle="round,pad=0.01", facecolor=CARD,
        edgecolor=GREEN, linewidth=2, transform=fig.transFigure,
    )
    fig.patches.append(rect_ins)

    fig.text(ins_x + 0.015, ins_y + ins_h - 0.015, "WHY TIERED THRESHOLDS WORK",
             va="top", fontsize=11, fontweight="bold", color=GREEN)

    insights = [
        "Tighter filters for mid/small caps remove 81 marginal",
        "trades that diluted the overall edge.",
        "",
        "The result: nearly identical cumulative returns (+138%",
        "vs +133%) with 21% fewer trades and better risk metrics",
        "across the board.",
        "",
        "Every bucket now contributes positive Sharpe (1.50 to",
        "4.22), eliminating the drag from weak mid-cap setups.",
    ]
    for i, line in enumerate(insights):
        fig.text(ins_x + 0.015, ins_y + ins_h - 0.045 - i * 0.022,
                 line, fontsize=9, color=TEXT if line else DIM)

    # Footer
    fig.text(0.5, 0.008,
             "Data: yfinance  |  S&P 500  |  ~10 years per ticker  |  Market caps as of June 2025",
             ha="center", fontsize=8, color=DIM)

    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, "sp500_tiered_thresholds_slide.png")
    fig.savefig(path, dpi=150, facecolor=BG, bbox_inches="tight")
    print(f"Saved: {path}")
    plt.close(fig)


if __name__ == "__main__":
    draw_slide()
