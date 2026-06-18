"""Generate a presentation slide for the combined tiered strategy results."""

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
    fig.text(0.5, 0.96, "Final Strategy: Tiered Thresholds + Tiered ATR Stops",
             ha="center", va="top", fontsize=22, fontweight="bold", color=WHITE)
    fig.text(0.5, 0.925,
             "S&P 500  |  Mega/Large: Gap>3% Vol>1.5x, 0.5 ATR  |  Mid/Small: Gap>5% Vol>2x, 1.0 ATR  |  1-Day Hold  |  1R per trade",
             ha="center", va="top", fontsize=10, color=DIM)

    # ---- ROW 1: Headline stat cards ----
    card_y = 0.76
    card_h = 0.12
    card_w = 0.155

    cards = [
        {"x": 0.03, "title": "R-SHARPE", "value": "2.94", "sub": "Annualized", "color": GREEN},
        {"x": 0.20, "title": "WIN RATE", "value": "53.7%", "sub": "Stopped: 24.9%", "color": GREEN},
        {"x": 0.37, "title": "R / TRADE", "value": "+0.201R", "sub": "Expectancy", "color": GREEN},
        {"x": 0.54, "title": "PROFIT FACTOR", "value": "1.63", "sub": "R-normalized", "color": GREEN},
        {"x": 0.71, "title": "R-CUMULATIVE", "value": "+70.2R", "sub": "350 trades", "color": CYAN},
        {"x": 0.88, "title": "RAW CUMUL", "value": "+155%", "sub": "Sharpe 2.72", "color": CYAN},
    ]

    for c in cards:
        rect = mpatches.FancyBboxPatch(
            (c["x"], card_y), card_w, card_h,
            boxstyle="round,pad=0.01", facecolor=CARD,
            edgecolor=c["color"], linewidth=2, transform=fig.transFigure,
        )
        fig.patches.append(rect)
        fig.text(c["x"] + card_w / 2, card_y + card_h - 0.012, c["title"],
                 ha="center", va="top", fontsize=8, fontweight="bold", color=c["color"])
        fig.text(c["x"] + card_w / 2, card_y + card_h / 2 + 0.005, c["value"],
                 ha="center", va="center", fontsize=20, fontweight="bold", color=WHITE)
        fig.text(c["x"] + card_w / 2, card_y + 0.025, c["sub"],
                 ha="center", va="center", fontsize=8, color=DIM)

    # ---- ROW 2 LEFT: Per-bucket performance bar chart ----
    ax1 = fig.add_axes([0.06, 0.32, 0.42, 0.36])
    ax1.set_facecolor(CARD)

    buckets = ["Mega\n>$200B", "Large\n$50-200B", "Mid\n$15-50B", "Small\n<$15B"]
    r_sharpes = [4.36, 2.36, 2.51, 3.72]
    r_per_trade = [0.363, 0.181, 0.099, 0.178]
    trades_n = [81, 146, 95, 28]
    bcolors = [GREEN, CYAN, AMBER, RED]

    x = np.arange(len(buckets))
    w = 0.3

    bars_s = ax1.bar(x - w / 2, r_sharpes, w, color=bcolors, alpha=0.85, label="R-Sharpe")
    bars_r = ax1.bar(x + w / 2, [r * 10 for r in r_per_trade], w,
                     color=bcolors, alpha=0.4, label="R/trade \u00d710")

    for i, (bar, s) in enumerate(zip(bars_s, r_sharpes)):
        ax1.text(bar.get_x() + bar.get_width() / 2, s + 0.15,
                 f"{s:.2f}", ha="center", fontsize=8, color=bcolors[i], fontweight="bold")

    for i, (bar, r, n) in enumerate(zip(bars_r, r_per_trade, trades_n)):
        ax1.text(bar.get_x() + bar.get_width() / 2, r * 10 + 0.15,
                 f"+{r:.3f}R\n(n={n})", ha="center", fontsize=7, color=bcolors[i])

    ax1.axhline(0, color=TEXT, linewidth=0.5, alpha=0.3)
    ax1.set_xticks(x)
    ax1.set_xticklabels(buckets, fontsize=9, color=TEXT)
    ax1.set_title("R-Sharpe & Expectancy by Market Cap Bucket",
                  fontsize=11, color=TEXT, fontweight="bold", pad=10)
    ax1.legend(fontsize=9, loc="upper right", facecolor=CARD, edgecolor=GRID, labelcolor=TEXT)
    ax1.set_ylim(0, 6)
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

    ax2.set_title("Per-Bucket Breakdown",
                  fontsize=12, color=TEXT, fontweight="bold", pad=12)

    table_data = [
        ["", "Trades", "WR", "Stop%", "R/trade", "R-PF", "R-Sharpe", "R-Cumul"],
        ["Mega", "81", "55.6%", "32.1%", "+0.363R", "2.01", "4.36", "+29.4R"],
        ["Large", "146", "52.1%", "35.6%", "+0.181R", "1.45", "2.36", "+26.5R"],
        ["Mid", "95", "52.6%", "5.3%", "+0.099R", "1.47", "2.51", "+9.4R"],
        ["Small", "28", "60.7%", "14.3%", "+0.178R", "2.08", "3.72", "+5.0R"],
        ["ALL", "350", "53.7%", "24.9%", "+0.201R", "1.63", "2.94", "+70.2R"],
    ]

    row_colors = [CYAN, GREEN, CYAN, AMBER, RED, WHITE]
    col_x = [0.01, 0.11, 0.22, 0.34, 0.47, 0.61, 0.74, 0.88]

    for ri, row_data in enumerate(table_data):
        y = 0.92 - ri * 0.14
        for ci, cell in enumerate(row_data):
            if ri == 0:
                color = CYAN
                weight = "bold"
                size = 9
            elif ci == 0:
                color = row_colors[ri]
                weight = "bold"
                size = 10
            elif ri == 5:  # ALL row
                color = WHITE
                weight = "bold"
                size = 10
            else:
                color = TEXT
                weight = "normal"
                size = 9

            ha = "left" if ci == 0 else "center"
            ax2.text(col_x[ci], y, cell, ha=ha, va="center", fontsize=size,
                     color=color, fontweight=weight, transform=ax2.transAxes)

        if ri == 0:
            ax2.plot([0.0, 1.0], [0.84, 0.84], color=GRID, linewidth=0.8,
                     transform=ax2.transAxes, clip_on=False)
        if ri == 4:
            ax2.plot([0.0, 1.0], [y - 0.07, y - 0.07], color=GRID, linewidth=1.2,
                     transform=ax2.transAxes, clip_on=False)

    # ---- ROW 3 LEFT: Strategy evolution comparison ----
    ev_x = 0.06
    ev_y = 0.04
    ev_w = 0.42
    ev_h = 0.22
    rect_ev = mpatches.FancyBboxPatch(
        (ev_x, ev_y), ev_w, ev_h,
        boxstyle="round,pad=0.01", facecolor=CARD,
        edgecolor=CYAN, linewidth=2, transform=fig.transFigure,
    )
    fig.patches.append(rect_ev)

    fig.text(ev_x + 0.015, ev_y + ev_h - 0.015, "STRATEGY EVOLUTION",
             va="top", fontsize=11, fontweight="bold", color=CYAN)

    evolutions = [
        (DIM,   "V1  Uniform thresholds, 1 ATR:", "387 trades, Sharpe 2.02, +133%"),
        (DIM,   "V2  Tiered thresholds, 1 ATR:",  "306 trades, Sharpe 2.52, +139%"),
        (AMBER, "V3  Tiered thresh + tiered ATR:", "306 trades, Sharpe 3.16, +159%"),
        (GREEN, "V4  V3 + re-entry after stop:",   "350 trades, Sharpe 2.72, +155%"),
    ]

    for i, (color, label, stats) in enumerate(evolutions):
        y_pos = ev_y + ev_h - 0.055 - i * 0.055
        fig.text(ev_x + 0.015, y_pos, label, fontsize=9, fontweight="bold", color=color)
        fig.text(ev_x + 0.015, y_pos - 0.022, stats, fontsize=9, color=TEXT)

    # ---- ROW 3 RIGHT: Tier rules card ----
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

    fig.text(ins_x + 0.015, ins_y + ins_h - 0.015, "TIERED FILTER RULES",
             va="top", fontsize=11, fontweight="bold", color=GREEN)

    tier_lines = [
        (GREEN, "Mega (>$200B):",  "Gap>3%, Vol>1.5x, 0.5 ATR stop"),
        (CYAN,  "Large ($50-200B):", "Gap>3%, Vol>1.5x, 0.5 ATR stop"),
        (AMBER, "Mid ($15-50B):",  "Gap>5%, Vol>2.0x, 1.0 ATR stop"),
        (RED,   "Small (<$15B):",  "Gap>5%, Vol>2.0x, 1.0 ATR stop"),
    ]

    for i, (color, label, rule) in enumerate(tier_lines):
        y_pos = ins_y + ins_h - 0.055 - i * 0.042
        fig.text(ins_x + 0.015, y_pos, label, fontsize=9, fontweight="bold", color=color)
        fig.text(ins_x + 0.17, y_pos, rule, fontsize=9, color=WHITE)

    # Footer
    fig.text(0.5, 0.008,
             "Data: yfinance  |  S&P 500  |  1R risk per trade  |  Market caps as of June 2025",
             ha="center", fontsize=8, color=DIM)

    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, "sp500_tiered_strategy_slide.png")
    fig.savefig(path, dpi=150, facecolor=BG, bbox_inches="tight")
    print(f"Saved: {path}")
    plt.close(fig)


if __name__ == "__main__":
    draw_slide()
