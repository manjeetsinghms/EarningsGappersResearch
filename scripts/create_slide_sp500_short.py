"""Generate an investor-facing presentation slide summarizing the S&P 500 short-side analysis."""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import os

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "analysis_sp500_short")

BG = "#181C20"
CARD = "#23272E"
TEXT = "#E0E0E0"
GRID = "#333840"
DIM = "#888888"
CYAN = "#00E5FF"
MAGENTA = "#FF4081"
GREEN = "#69F0AE"
AMBER = "#FFD740"
RED = "#FF5252"
WHITE = "#FFFFFF"


def draw_slide():
    fig = plt.figure(figsize=(20, 11.25), dpi=150)
    fig.patch.set_facecolor(BG)

    # ---- HEADER ----
    fig.text(0.5, 0.955, "Post-Earnings Gap-Down: Bounce-Short Strategy",
             ha="center", va="top", fontsize=22, fontweight="bold", color=WHITE)
    fig.text(0.5, 0.92, "S&P 500  |  10 Years  |  573 Qualifying Earnings Events  |  379 Bounce-Short Trades",
             ha="center", va="top", fontsize=12, color=DIM)

    # ---- ROW 1: Three key stat cards ----
    card_y = 0.76
    card_h = 0.1
    card_w = 0.27
    cards = [
        {"x": 0.06, "title": "DAY 1 HIGH HOLDS", "big": "72%",
         "sub": "as resistance within 5 trading days",
         "detail": "Similar to Day 1 Low support on long side (78%)", "color": RED},
        {"x": 0.37, "title": "1-DAY HOLD WIN RATE", "big": "49.9%",
         "sub": "Profit Factor 0.89  |  Sharpe -0.62",
         "detail": "-42% cumulative  |  NO EDGE", "color": RED},
        {"x": 0.68, "title": "ALL SHARPES NEGATIVE", "big": "No Edge",
         "sub": "1D: -0.62  |  5D: -0.26  |  10D: -0.34",
         "detail": "Short side consistently loses money", "color": RED},
    ]

    for c in cards:
        rect = mpatches.FancyBboxPatch(
            (c["x"], card_y), card_w, card_h,
            boxstyle="round,pad=0.01", facecolor=CARD,
            edgecolor=c["color"], linewidth=2, transform=fig.transFigure,
        )
        fig.patches.append(rect)
        fig.text(c["x"] + card_w / 2, card_y + card_h - 0.015, c["title"],
                 ha="center", va="top", fontsize=10, fontweight="bold", color=c["color"])
        fig.text(c["x"] + card_w / 2, card_y + card_h / 2 + 0.005, c["big"],
                 ha="center", va="center", fontsize=28, fontweight="bold", color=WHITE)
        fig.text(c["x"] + card_w / 2, card_y + 0.025, c["sub"],
                 ha="center", va="center", fontsize=9, color=DIM)
        fig.text(c["x"] + card_w / 2, card_y + 0.008, c["detail"],
                 ha="center", va="center", fontsize=8, color=DIM)

    # ---- ROW 2 LEFT: Resistance level bar chart ----
    ax1 = fig.add_axes([0.06, 0.32, 0.42, 0.35])
    ax1.set_facecolor(CARD)

    days = [1, 2, 3, 4, 5]
    above_close = [49.7, 59.2, 64.2, 68.9, 71.2]
    above_high = [7.0, 13.6, 18.0, 24.3, 28.1]

    x = np.arange(len(days))
    w = 0.35
    ax1.bar(x - w / 2, above_close, w, color=RED, alpha=0.7, label="Above D1 Close")
    ax1.bar(x + w / 2, above_high, w, color=MAGENTA, alpha=0.7, label="Above D1 High")

    for i, (vc, vh) in enumerate(zip(above_close, above_high)):
        ax1.text(x[i] - w / 2, vc + 1.5, f"{vc:.0f}%", ha="center", fontsize=7, color=RED, fontweight="bold")
        ax1.text(x[i] + w / 2, vh + 1.5, f"{vh:.0f}%", ha="center", fontsize=7, color=MAGENTA, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels([f"Day {d}" for d in days], fontsize=9, color=TEXT)
    ax1.set_ylabel("% Breached", fontsize=10, color=TEXT)
    ax1.set_title("Resistance Level Breach Rates After Gap-Down", fontsize=12, color=TEXT, fontweight="bold", pad=10)
    ax1.legend(fontsize=8, loc="upper left", facecolor=CARD, edgecolor=GRID, labelcolor=TEXT)
    ax1.set_ylim(0, 90)
    ax1.tick_params(colors=TEXT, labelsize=8)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.spines["left"].set_color(GRID)
    ax1.spines["bottom"].set_color(GRID)
    ax1.grid(axis="y", color=GRID, alpha=0.4, linewidth=0.5)

    ax1.annotate("Day 1 High = resistance\n(holds 72%)",
                 xy=(4, 28), xytext=(2.5, 55),
                 fontsize=9, color=RED, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=RED, lw=1.5),
                 bbox=dict(boxstyle="round,pad=0.3", facecolor=BG, edgecolor=RED, alpha=0.8))

    # ---- ROW 2 RIGHT: Strategy performance table ----
    ax2 = fig.add_axes([0.55, 0.32, 0.4, 0.35])
    ax2.set_facecolor(CARD)
    ax2.axis("off")

    ax2.set_title("Bounce-Short + 1 ATR Stop Performance", fontsize=12,
                   color=TEXT, fontweight="bold", pad=10)

    table_data = [
        ["", "Hold 1D", "Hold 5D", "Hold 10D"],
        ["Trades", "379", "378", "376"],
        ["Win Rate", "49.9%", "40.7%", "35.1%"],
        ["Stopped Out", "10.0%", "43.1%", "54.8%"],
        ["Mean Return", "-0.11%", "-0.18%", "-0.41%"],
        ["Avg Win", "+1.81%", "+4.25%", "+5.55%"],
        ["Avg Loss", "-2.03%", "-3.23%", "-3.63%"],
        ["Profit Factor", "0.89", "0.91", "0.83"],
        ["Sharpe Ratio", "-0.62", "-0.26", "-0.34"],
        ["Cumulative", "-42.0%", "-68.6%", "-153.6%"],
    ]

    col_positions = [0.03, 0.27, 0.52, 0.77]
    for row_i, row_data in enumerate(table_data):
        y = 0.92 - row_i * 0.088
        for col_i, cell in enumerate(row_data):
            x_pos = col_positions[col_i]
            if row_i == 0:
                color = CYAN
                weight = "bold"
                size = 10
            elif col_i == 0:
                color = DIM
                weight = "normal"
                size = 9
            else:
                if cell.startswith("-") and row_i > 0:
                    color = RED
                    weight = "bold"
                else:
                    color = TEXT
                    weight = "normal"
                size = 10

            ha = "left" if col_i == 0 else "center"
            ax2.text(x_pos, y, cell, ha=ha, va="center", fontsize=size,
                     color=color, fontweight=weight, transform=ax2.transAxes)

        if row_i == 0:
            ax2.plot([0.01, 0.99], [0.885, 0.885], color=GRID, linewidth=0.8,
                     transform=ax2.transAxes, clip_on=False)

    # ---- ROW 3: Strategy description + key insight ----
    strat_x = 0.06
    strat_y = 0.04
    strat_w = 0.42
    strat_h = 0.22
    rect3 = mpatches.FancyBboxPatch(
        (strat_x, strat_y), strat_w, strat_h,
        boxstyle="round,pad=0.01", facecolor=CARD,
        edgecolor=GRID, linewidth=1, transform=fig.transFigure,
    )
    fig.patches.append(rect3)

    fig.text(strat_x + 0.015, strat_y + strat_h - 0.015, "STRATEGY RULES (SHORT)",
             va="top", fontsize=11, fontweight="bold", color=CYAN)

    rules = [
        ("Setup:", "S&P 500 stock gaps down >3% on earnings, closes below open,"),
        ("", "volume >1.5x the 3-month average."),
        ("Entry:", "Short at close on the first day that closes above the"),
        ("", "earnings Day 1 close but remains below the Day 1 high."),
        ("Stop:", "Entry price plus 1 ATR(14)."),
        ("Exit:", "Close of Day N after entry, or stop hit (whichever first)."),
        ("Returns:", "Close-to-close (short at entry close, cover at exit close)."),
    ]

    for i, (label, text) in enumerate(rules):
        y_pos = strat_y + strat_h - 0.045 - i * 0.025
        if label:
            fig.text(strat_x + 0.015, y_pos, label, fontsize=9, fontweight="bold", color=AMBER)
            fig.text(strat_x + 0.065, y_pos, text, fontsize=9, color=TEXT)
        else:
            fig.text(strat_x + 0.065, y_pos, text, fontsize=9, color=TEXT)

    # Key insight box
    ins_x = 0.55
    ins_y = 0.04
    ins_w = 0.4
    ins_h = 0.22
    rect4 = mpatches.FancyBboxPatch(
        (ins_x, ins_y), ins_w, ins_h,
        boxstyle="round,pad=0.01", facecolor=CARD,
        edgecolor=RED, linewidth=2, transform=fig.transFigure,
    )
    fig.patches.append(rect4)

    fig.text(ins_x + 0.015, ins_y + ins_h - 0.015, "KEY FINDING: NO EDGE ON SHORT SIDE",
             va="top", fontsize=11, fontweight="bold", color=RED)

    insights = [
        "The mirror-image short strategy shows NO edge. All hold periods",
        "have negative Sharpe ratios and cumulative losses.",
        "",
        "While Day 1 High holds as resistance 72% of the time (similar to",
        "Day 1 Low as support at 78%), the bounce-short entry does not",
        "generate profitable trades.",
        "",
        "This asymmetry is consistent with the long-term upward bias in",
        "equities and institutional buy-the-dip behavior in S&P 500 stocks.",
    ]
    for i, line in enumerate(insights):
        fig.text(ins_x + 0.015, ins_y + ins_h - 0.045 - i * 0.022,
                 line, fontsize=9, color=TEXT if line else DIM)

    # Footer
    fig.text(0.5, 0.008,
             "Data: yfinance  |  S&P 500  |  ~10 years  |  499 tickers, 11,771 quarterly earnings events",
             ha="center", fontsize=8, color=DIM)

    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, "sp500_short_strategy_slide.png")
    fig.savefig(path, dpi=150, facecolor=BG, bbox_inches="tight")
    print(f"Saved: {path}")
    plt.close(fig)


if __name__ == "__main__":
    draw_slide()
