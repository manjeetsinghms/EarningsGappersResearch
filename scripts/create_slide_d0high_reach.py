"""
Slide: Does Next Day Reach Earnings Day High?
Gap >5%, S&P 500, 15 years (2011-2026)
"""

import matplotlib
matplotlib.use("Agg")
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
    fig.text(0.5, 0.97, "Does the Next Day Reach Earnings Day High?",
             ha="center", va="top", fontsize=24, fontweight="bold", color=WHITE)
    fig.text(0.5, 0.935,
             "S&P 500  |  Gap >5% on Earnings  |  15-Year Study (2011\u20132026)  |  1,772 Events",
             ha="center", va="top", fontsize=11, color=DIM)

    # ---- HEADLINE STAT CARDS ----
    card_y = 0.78
    card_h = 0.11
    card_w = 0.28

    # Left card: bottom 67%
    for cx, title, value, sub, color in [
        (0.05, "CLOSE IN BOTTOM 2/3 OF RANGE", "81.6%", "Day 1 NEVER reaches D0 High  (1,198 events)", RED),
        (0.36, "CLOSE IN TOP 1/3 OF RANGE", "40.9%", "Day 1 NEVER reaches D0 High  (574 events)", GREEN),
        (0.67, "SIGNAL STRENGTH", "2.0x", "Bottom 2/3 fails to reach high 2x more often", CYAN),
    ]:
        rect = mpatches.FancyBboxPatch(
            (cx, card_y), card_w, card_h,
            boxstyle="round,pad=0.01", facecolor=CARD,
            edgecolor=color, linewidth=2, transform=fig.transFigure,
        )
        fig.patches.append(rect)
        fig.text(cx + card_w / 2, card_y + card_h - 0.012, title,
                 ha="center", va="top", fontsize=8, fontweight="bold", color=color)
        fig.text(cx + card_w / 2, card_y + card_h / 2 + 0.005, value,
                 ha="center", va="center", fontsize=26, fontweight="bold", color=WHITE)
        fig.text(cx + card_w / 2, card_y + 0.018, sub,
                 ha="center", va="center", fontsize=7.5, color=DIM)

    # ---- LEFT CHART: Bar chart - Never reaches D0 High by day ----
    ax1 = fig.add_axes([0.06, 0.32, 0.42, 0.40])
    ax1.set_facecolor(CARD)

    days = ["Day 1", "Day 2", "Day 3", "Day 4", "Day 5"]
    bot67_never = [81.6, 70.7, 63.9, 59.4, 56.7]
    top33_never = [40.9, 30.3, 26.1, 24.0, 22.1]

    x = np.arange(len(days))
    w = 0.32

    bars1 = ax1.bar(x - w/2, bot67_never, w, color=RED, alpha=0.85, label="Close in Bottom 2/3")
    bars2 = ax1.bar(x + w/2, top33_never, w, color=GREEN, alpha=0.85, label="Close in Top 1/3")

    for bar, val in zip(bars1, bot67_never):
        ax1.text(bar.get_x() + bar.get_width()/2, val + 1.5,
                 f"{val:.1f}%", ha="center", fontsize=9, fontweight="bold", color=RED)
    for bar, val in zip(bars2, top33_never):
        ax1.text(bar.get_x() + bar.get_width()/2, val + 1.5,
                 f"{val:.1f}%", ha="center", fontsize=9, fontweight="bold", color=GREEN)

    ax1.set_xticks(x)
    ax1.set_xticklabels(days, fontsize=10, color=TEXT)
    ax1.set_ylabel("% That NEVER Reach D0 High", fontsize=10, color=TEXT)
    ax1.set_title("D0 High Never Reached (Cumulative by Day)",
                  fontsize=12, fontweight="bold", color=TEXT, pad=10)
    ax1.set_ylim(0, 95)
    ax1.legend(fontsize=9, loc="upper right", facecolor=CARD, edgecolor=GRID, labelcolor=TEXT)
    ax1.tick_params(colors=TEXT, labelsize=9)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.spines["left"].set_color(GRID)
    ax1.spines["bottom"].set_color(GRID)
    ax1.grid(axis="y", color=GRID, alpha=0.4, linewidth=0.5)

    # ---- RIGHT: Visual diagram + data table ----
    ax2 = fig.add_axes([0.55, 0.32, 0.42, 0.40])
    ax2.set_facecolor(CARD)
    ax2.axis("off")

    ax2.set_title("Day 0 Close Position \u2192 Next-Day Behavior",
                  fontsize=12, fontweight="bold", color=TEXT, pad=12)

    # Draw a candle diagram
    # Day 0 candle (tall green bar)
    candle_x = 0.15
    candle_w = 0.08
    candle_bottom = 0.15
    candle_top = 0.85
    candle_h = candle_top - candle_bottom

    # Full range bar (wick)
    ax2.plot([candle_x + candle_w/2, candle_x + candle_w/2],
             [candle_bottom, candle_top], color=DIM, linewidth=1.5,
             transform=ax2.transAxes)

    # Body (green, open near bottom, close varies)
    body_bottom = candle_bottom + 0.05
    body_top = candle_top - 0.05
    body = mpatches.FancyBboxPatch(
        (candle_x, body_bottom), candle_w, body_top - body_bottom,
        boxstyle="round,pad=0.005", facecolor=GREEN, alpha=0.3,
        edgecolor=GREEN, linewidth=1, transform=ax2.transAxes,
    )
    ax2.add_patch(body)

    # Dashed lines for zones
    # Top 1/3 line
    third_line = candle_bottom + candle_h * 0.667
    ax2.plot([candle_x - 0.03, 0.55], [third_line, third_line],
             color=AMBER, linewidth=1.2, linestyle="--", transform=ax2.transAxes, alpha=0.8)
    ax2.text(0.56, third_line, "Top 1/3 line (67%)", fontsize=8, color=AMBER,
             va="center", transform=ax2.transAxes)

    # Midpoint line
    mid_line = candle_bottom + candle_h * 0.5
    ax2.plot([candle_x - 0.03, 0.55], [mid_line, mid_line],
             color=DIM, linewidth=0.8, linestyle=":", transform=ax2.transAxes, alpha=0.6)
    ax2.text(0.56, mid_line, "Midpoint (50%)", fontsize=7, color=DIM,
             va="center", transform=ax2.transAxes)

    # High line
    ax2.plot([candle_x - 0.05, 0.55], [candle_top, candle_top],
             color=WHITE, linewidth=1.5, linestyle="-", transform=ax2.transAxes, alpha=0.6)
    ax2.text(0.56, candle_top, "D0 HIGH", fontsize=9, color=WHITE,
             va="center", fontweight="bold", transform=ax2.transAxes)

    # Low line
    ax2.text(0.56, candle_bottom, "D0 LOW", fontsize=9, color=WHITE,
             va="center", fontweight="bold", transform=ax2.transAxes)

    # Zone labels on the candle
    # Top 1/3 zone
    zone_top_y = (candle_top + third_line) / 2
    ax2.text(candle_x + candle_w + 0.02, zone_top_y, "TOP 1/3",
             fontsize=8, fontweight="bold", color=GREEN, va="center", transform=ax2.transAxes)
    ax2.text(candle_x + candle_w + 0.02, zone_top_y - 0.05, "41% fail Day 1",
             fontsize=7, color=GREEN, va="center", transform=ax2.transAxes)

    # Bottom 2/3 zone
    zone_bot_y = (third_line + candle_bottom) / 2
    ax2.text(candle_x + candle_w + 0.02, zone_bot_y + 0.03, "BOTTOM 2/3",
             fontsize=8, fontweight="bold", color=RED, va="center", transform=ax2.transAxes)
    ax2.text(candle_x + candle_w + 0.02, zone_bot_y - 0.02, "82% fail Day 1",
             fontsize=7, color=RED, va="center", transform=ax2.transAxes)

    # ---- BOTTOM LEFT: Gap severity breakdown ----
    bl_x = 0.06
    bl_y = 0.04
    bl_w = 0.42
    bl_h = 0.22
    rect_bl = mpatches.FancyBboxPatch(
        (bl_x, bl_y), bl_w, bl_h,
        boxstyle="round,pad=0.01", facecolor=CARD,
        edgecolor=AMBER, linewidth=2, transform=fig.transFigure,
    )
    fig.patches.append(rect_bl)

    fig.text(bl_x + 0.015, bl_y + bl_h - 0.015, "BY GAP SIZE (Bottom 2/3 Close)",
             va="top", fontsize=11, fontweight="bold", color=AMBER)

    gap_rows = [
        ("", "Events", "D1 Never", "D3 Never", "D5 Never"),
        ("Gap >5%", "1,198", "81.6%", "63.9%", "56.7%"),
        ("Gap >7%", "727", "79.9%", "—", "54.7%"),
        ("Gap >10%", "346", "78.0%", "—", "53.8%"),
    ]

    col_x_gap = [0.01, 0.18, 0.35, 0.55, 0.78]

    for ri, row_data in enumerate(gap_rows):
        y = bl_y + bl_h - 0.055 - ri * 0.045
        for ci, cell in enumerate(row_data):
            if ri == 0:
                color = AMBER; weight = "bold"; size = 8
            elif ci == 0:
                color = WHITE; weight = "bold"; size = 9
            else:
                color = TEXT; weight = "normal"; size = 9
            fig.text(bl_x + col_x_gap[ci], y, cell, fontsize=size,
                     fontweight=weight, color=color)

    fig.text(bl_x + 0.015, bl_y + 0.015,
             "D0 High acts as resistance regardless of gap size \u2014 even >10% gaps fail 78% on Day 1",
             fontsize=7.5, color=DIM)

    # ---- BOTTOM RIGHT: Key insight card ----
    br_x = 0.55
    br_y = 0.04
    br_w = 0.42
    br_h = 0.22
    rect_br = mpatches.FancyBboxPatch(
        (br_x, br_y), br_w, br_h,
        boxstyle="round,pad=0.01", facecolor=CARD,
        edgecolor=CYAN, linewidth=2, transform=fig.transFigure,
    )
    fig.patches.append(rect_br)

    fig.text(br_x + 0.015, br_y + br_h - 0.015, "KEY INSIGHT",
             va="top", fontsize=11, fontweight="bold", color=CYAN)

    insights = [
        ("When a stock gaps up >5% but closes weak (bottom 2/3),", TEXT, "normal"),
        ("the Day 0 High becomes a ceiling:", TEXT, "normal"),
        ("", DIM, "normal"),
        ("\u2022  82% of the time, next day never touches it", WHITE, "bold"),
        ("\u2022  57% still haven't reached it after 5 days", WHITE, "bold"),
        ("\u2022  This is 2x the failure rate vs strong closes", WHITE, "bold"),
        ("", DIM, "normal"),
        ("Weak close = institutional selling into the gap.", DIM, "normal"),
        ("Pullback-buy profits from recovery toward this ceiling.", DIM, "normal"),
    ]

    for i, (line, color, weight) in enumerate(insights):
        y_pos = br_y + br_h - 0.04 - i * 0.022
        fig.text(br_x + 0.015, y_pos, line, fontsize=8, color=color, fontweight=weight)

    # Footer
    fig.text(0.5, 0.008,
             "Data: yfinance  |  S&P 500  |  15-Year Period (Jun 2011 \u2013 Jun 2026)  |  1,772 gap-up earnings events (>5%)",
             ha="center", fontsize=8, color=DIM)

    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, "sp500_d0high_reach_slide.png")
    fig.savefig(path, dpi=150, facecolor=BG, bbox_inches="tight")
    print(f"Saved: {path}")
    plt.close(fig)


if __name__ == "__main__":
    draw_slide()
