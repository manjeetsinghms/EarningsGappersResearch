"""Generate presentation slide for Day 2 follow-through analysis."""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import os

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "day2_analysis")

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
    fig.text(0.5, 0.96, "Day 2 Follow-Through: When Does Day 2 Close Above Day 1 High?",
             ha="center", va="top", fontsize=22, fontweight="bold", color=WHITE)
    fig.text(0.5, 0.925,
             "S&P 500 Mega + Large Cap  |  Gap >3%  |  Vol >1.5x  |  Bullish D1 Close  |  274 Events",
             ha="center", va="top", fontsize=10, color=DIM)

    # ---- ROW 1: Three headline stat cards ----
    card_y = 0.78
    card_h = 0.10
    card_w = 0.28

    cards = [
        {"x": 0.06, "title": "D2 CLOSE > D1 HIGH", "value": "32.1%",
         "sub": "88 / 274 events", "color": CYAN},
        {"x": 0.37, "title": "D1 HIGH HOLDS AS RESISTANCE", "value": "67.9%",
         "sub": "186 / 274 — D2 close at or below D1 High", "color": GREEN},
        {"x": 0.68, "title": "D2 HIGH BREACHES D1 HIGH", "value": "55.1%",
         "sub": "151 / 274 intraday — but fades back", "color": AMBER},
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
        fig.text(c["x"] + card_w / 2, card_y + card_h / 2 + 0.005, c["value"],
                 ha="center", va="center", fontsize=24, fontweight="bold", color=WHITE)
        fig.text(c["x"] + card_w / 2, card_y + 0.018, c["sub"],
                 ha="center", va="center", fontsize=8, color=DIM)

    # ---- ROW 2 LEFT: Close Zone bar chart ----
    ax1 = fig.add_axes([0.06, 0.38, 0.28, 0.32])
    ax1.set_facecolor(CARD)

    zones = ["Top 33%", "Mid 33%", "Bot 33%"]
    zone_n = [181, 79, 14]
    zone_rate = [36.5, 24.1, 21.4]
    zone_colors = [GREEN, AMBER, RED]

    x = np.arange(len(zones))
    bars = ax1.bar(x, zone_rate, 0.5, color=zone_colors, alpha=0.85)

    for i, (bar, rate, n) in enumerate(zip(bars, zone_rate, zone_n)):
        ax1.text(bar.get_x() + bar.get_width() / 2, rate + 1.5,
                 f"{rate:.1f}%\n(n={n})", ha="center", fontsize=8,
                 color=zone_colors[i], fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(zones, fontsize=9, color=TEXT)
    ax1.set_title("1) D1 Close Zone\n% Where D2 Close > D1 High",
                  fontsize=10, color=TEXT, fontweight="bold", pad=8)
    ax1.set_ylim(0, 50)
    ax1.set_ylabel("D2 > D1 High %", fontsize=9, color=TEXT)
    ax1.tick_params(colors=TEXT, labelsize=8)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.spines["left"].set_color(GRID)
    ax1.spines["bottom"].set_color(GRID)
    ax1.grid(axis="y", color=GRID, alpha=0.4, linewidth=0.5)

    # ---- ROW 2 CENTER: Volume Multiple bar chart ----
    ax2 = fig.add_axes([0.39, 0.38, 0.28, 0.32])
    ax2.set_facecolor(CARD)

    vol_labels = ["1.5-2x", "2-3x", "3-5x", "5x+"]
    vol_n = [42, 103, 98, 31]
    vol_rate = [35.7, 35.0, 28.6, 29.0]
    vol_colors = [GREEN, GREEN, AMBER, AMBER]

    x2 = np.arange(len(vol_labels))
    bars2 = ax2.bar(x2, vol_rate, 0.5, color=vol_colors, alpha=0.85)

    for i, (bar, rate, n) in enumerate(zip(bars2, vol_rate, vol_n)):
        ax2.text(bar.get_x() + bar.get_width() / 2, rate + 1.5,
                 f"{rate:.1f}%\n(n={n})", ha="center", fontsize=8,
                 color=vol_colors[i], fontweight="bold")

    ax2.set_xticks(x2)
    ax2.set_xticklabels(vol_labels, fontsize=9, color=TEXT)
    ax2.set_title("2) D1 Volume Multiple\n% Where D2 Close > D1 High",
                  fontsize=10, color=TEXT, fontweight="bold", pad=8)
    ax2.set_ylim(0, 50)
    ax2.set_ylabel("D2 > D1 High %", fontsize=9, color=TEXT)
    ax2.tick_params(colors=TEXT, labelsize=8)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.spines["left"].set_color(GRID)
    ax2.spines["bottom"].set_color(GRID)
    ax2.grid(axis="y", color=GRID, alpha=0.4, linewidth=0.5)

    # ---- ROW 2 RIGHT: D1 Range / ATR bar chart ----
    ax3 = fig.add_axes([0.72, 0.38, 0.25, 0.32])
    ax3.set_facecolor(CARD)

    atr_labels = ["<1.5x", "1.5-2.5x", "2.5-4x", "4x+"]
    atr_n = [59, 120, 76, 19]
    atr_rate = [35.6, 35.0, 30.3, 10.5]
    atr_colors = [GREEN, GREEN, AMBER, RED]

    x3 = np.arange(len(atr_labels))
    bars3 = ax3.bar(x3, atr_rate, 0.5, color=atr_colors, alpha=0.85)

    for i, (bar, rate, n) in enumerate(zip(bars3, atr_rate, atr_n)):
        ax3.text(bar.get_x() + bar.get_width() / 2, rate + 1.5,
                 f"{rate:.1f}%\n(n={n})", ha="center", fontsize=8,
                 color=atr_colors[i], fontweight="bold")

    ax3.set_xticks(x3)
    ax3.set_xticklabels(atr_labels, fontsize=9, color=TEXT)
    ax3.set_title("3) D1 Range / Pre-Earnings ATR(14)\n% Where D2 Close > D1 High",
                  fontsize=10, color=TEXT, fontweight="bold", pad=8)
    ax3.set_ylim(0, 50)
    ax3.set_ylabel("D2 > D1 High %", fontsize=9, color=TEXT)
    ax3.tick_params(colors=TEXT, labelsize=8)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    ax3.spines["left"].set_color(GRID)
    ax3.spines["bottom"].set_color(GRID)
    ax3.grid(axis="y", color=GRID, alpha=0.4, linewidth=0.5)

    # Annotate the 4x+ ATR bar
    ax3.annotate("Exhaustion\nbar — only\n10.5%",
                 xy=(3, 12), xytext=(1.8, 40),
                 fontsize=8, color=RED, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=RED, lw=1.5),
                 bbox=dict(boxstyle="round,pad=0.3", facecolor=BG, edgecolor=RED, alpha=0.8))

    # ---- ROW 3 LEFT: Cross-tab heatmap table ----
    ax4 = fig.add_axes([0.06, 0.04, 0.42, 0.28])
    ax4.set_facecolor(CARD)
    ax4.axis("off")

    ax4.set_title("Cross-Tab: Close Zone x D1 Range/ATR — D2 > D1 High %",
                  fontsize=11, color=TEXT, fontweight="bold", pad=10)

    # Header row
    headers = ["", "<1.5x ATR", "1.5-2.5x ATR", "2.5-4x ATR", "4x+ ATR"]
    col_x = [0.02, 0.20, 0.40, 0.62, 0.82]

    for ci, h in enumerate(headers):
        ax4.text(col_x[ci], 0.88, h, ha="left" if ci == 0 else "center",
                 va="center", fontsize=9, fontweight="bold", color=CYAN,
                 transform=ax4.transAxes)

    ax4.plot([0.0, 1.0], [0.80, 0.80], color=GRID, linewidth=0.8,
             transform=ax4.transAxes, clip_on=False)

    # Data rows: [zone, <1.5x, 1.5-2.5x, 2.5-4x, 4x+]
    # format: "rate% (n)"
    rows = [
        ("Top 33%", GREEN,
         ("37.1%", 35), ("41.8%", 79), ("35.8%", 53), ("7.1%", 14)),
        ("Middle 33%", AMBER,
         ("30.0%", 20), ("21.6%", 37), ("22.2%", 18), ("25.0%", 4)),
        ("Bottom 33%", RED,
         ("50.0%", 4), ("25.0%", 4), ("0.0%", 5), ("-", 0)),
    ]

    def rate_color(rate_str, n):
        """Color code by rate value."""
        if rate_str == "-" or n < 5:
            return DIM
        val = float(rate_str.replace("%", ""))
        if val >= 40:
            return GREEN
        elif val >= 30:
            return CYAN
        elif val >= 20:
            return AMBER
        else:
            return RED

    for ri, (zone, zcolor, *cells) in enumerate(rows):
        y = 0.65 - ri * 0.22
        ax4.text(col_x[0], y, zone, ha="left", va="center", fontsize=10,
                 fontweight="bold", color=zcolor, transform=ax4.transAxes)
        for ci, (rate, n) in enumerate(cells):
            cell_text = f"{rate}\n(n={n})" if rate != "-" else "-"
            c = rate_color(rate, n)
            ax4.text(col_x[ci + 1], y, cell_text, ha="center", va="center",
                     fontsize=10, fontweight="bold", color=c,
                     transform=ax4.transAxes)

    # Highlight best cell
    rect_hl = mpatches.FancyBboxPatch(
        (0.33, 0.52), 0.16, 0.20,
        boxstyle="round,pad=0.01", facecolor="none",
        edgecolor=GREEN, linewidth=2, linestyle="--",
        transform=ax4.transAxes,
    )
    ax4.add_patch(rect_hl)
    ax4.text(0.41, 0.48, "SWEET SPOT", ha="center", fontsize=7,
             fontweight="bold", color=GREEN, transform=ax4.transAxes)

    # ---- ROW 3 RIGHT: Key insights card ----
    ins_x = 0.55
    ins_y = 0.04
    ins_w = 0.42
    ins_h = 0.28
    rect_ins = mpatches.FancyBboxPatch(
        (ins_x, ins_y), ins_w, ins_h,
        boxstyle="round,pad=0.01", facecolor=CARD,
        edgecolor=CYAN, linewidth=2, transform=fig.transFigure,
    )
    fig.patches.append(rect_ins)

    fig.text(ins_x + 0.015, ins_y + ins_h - 0.015, "KEY FINDINGS",
             va="top", fontsize=11, fontweight="bold", color=CYAN)

    findings = [
        (GREEN, "Close Zone Matters:",
         "D1 close in top 33% of range -> 36.5% follow-through"),
        (GREEN, "",
         "vs 24.1% for middle, 21.4% for bottom. Strong close = momentum."),
        (AMBER, "Volume is NOT Predictive:",
         "Higher D1 volume slightly hurts D2 follow-through (29% vs 36%)."),
        (AMBER, "",
         "Mean vol: 3.16x (above) vs 3.31x (below). Exhaustion effect."),
        (RED, "Wide D1 Bars Kill Follow-Through:",
         "D1 range >4x ATR -> only 10.5% close above D1 high next day."),
        (RED, "",
         "Tight bars (<2.5x ATR) at ~35%. Range expansion = exhaustion."),
        (GREEN, "Best Setup:",
         "Top 33% close + 1.5-2.5x ATR range = 41.8% (33/79)."),
    ]

    for i, (color, label, text) in enumerate(findings):
        y_pos = ins_y + ins_h - 0.042 - i * 0.032
        if label:
            fig.text(ins_x + 0.015, y_pos, label, fontsize=8.5,
                     fontweight="bold", color=color)
            fig.text(ins_x + 0.20, y_pos, text, fontsize=8.5, color=TEXT)
        else:
            fig.text(ins_x + 0.20, y_pos, text, fontsize=8.5, color=TEXT)

    # ---- FOOTER ----
    fig.text(0.5, 0.008,
             "Data: yfinance  |  S&P 500 Mega+Large  |  Gap>3%, Vol>1.5x, Bullish Close  |  ATR(14) = 14 pre-earnings trading days",
             ha="center", fontsize=8, color=DIM)

    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, "day2_followthrough_slide.png")
    fig.savefig(path, dpi=150, facecolor=BG, bbox_inches="tight")
    print(f"Saved: {path}")
    plt.close(fig)


if __name__ == "__main__":
    draw_slide()
