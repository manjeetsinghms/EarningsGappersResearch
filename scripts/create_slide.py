"""Generate an investor-facing presentation slide summarizing the earnings gap-up analysis."""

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
MAGENTA = "#FF4081"
GREEN = "#69F0AE"
AMBER = "#FFD740"
WHITE = "#FFFFFF"


def draw_slide():
    fig = plt.figure(figsize=(20, 11.25), dpi=150)  # 16:9
    fig.patch.set_facecolor(BG)

    # ---- HEADER ----
    fig.text(0.5, 0.955, "Post-Earnings Gap-Up: Pullback-Buy Strategy",
             ha="center", va="top", fontsize=22, fontweight="bold", color=WHITE)
    fig.text(0.5, 0.92, "S&P 100  |  10 Years  |  152 Qualifying Earnings Events  |  105 Pullback Trades",
             ha="center", va="top", fontsize=12, color=DIM)

    # ---- ROW 1: Three key stat cards ----
    card_y = 0.76
    card_h = 0.1
    card_w = 0.27
    cards = [
        {"x": 0.06, "title": "DAY 1 LOW HOLDS", "big": "79-82%",
         "sub": "of the time within 5 trading days",
         "detail": "Vol>1.5x: 79%  |  Vol>3x: 82%", "color": GREEN},
        {"x": 0.37, "title": "1-DAY HOLD WIN RATE", "big": "63.8%",
         "sub": "Profit Factor 2.37  |  Sharpe 4.95",
         "detail": "+98% cumulative  |  Close-to-close return", "color": CYAN},
        {"x": 0.68, "title": "BEST SHARPE (1D HOLD)", "big": "4.95",
         "sub": "annualized — strongest risk-adjusted edge",
         "detail": "5D: 1.50  |  10D: 0.74", "color": AMBER},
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

    # ---- ROW 2 LEFT: Support level bar chart ----
    ax1 = fig.add_axes([0.06, 0.32, 0.42, 0.35])
    ax1.set_facecolor(CARD)

    days = [1, 2, 3, 4, 5]
    close_15 = [44.7, 57.2, 65.8, 69.7, 72.4]
    low_15 = [4.6, 11.2, 15.1, 17.8, 21.1]
    close_30 = [50.0, 60.5, 69.7, 72.4, 76.3]
    low_30 = [3.9, 7.9, 11.8, 14.5, 18.4]

    x = np.arange(len(days))
    w = 0.2
    ax1.bar(x - 1.5 * w, close_15, w, color=CYAN, alpha=0.7, label="Below D1 Close (1.5x)")
    ax1.bar(x - 0.5 * w, close_30, w, color=CYAN, alpha=0.4, label="Below D1 Close (3.0x)")
    ax1.bar(x + 0.5 * w, low_15, w, color=GREEN, alpha=0.7, label="Below D1 Low (1.5x)")
    ax1.bar(x + 1.5 * w, low_30, w, color=GREEN, alpha=0.4, label="Below D1 Low (3.0x)")

    # Annotate the low bars
    for i, (v15, v30) in enumerate(zip(low_15, low_30)):
        ax1.text(x[i] + 0.5 * w, v15 + 1.5, f"{v15:.0f}%", ha="center", fontsize=7, color=GREEN, fontweight="bold")
        ax1.text(x[i] + 1.5 * w, v30 + 1.5, f"{v30:.0f}%", ha="center", fontsize=7, color=GREEN, alpha=0.7)

    ax1.set_xticks(x)
    ax1.set_xticklabels([f"Day {d}" for d in days], fontsize=9, color=TEXT)
    ax1.set_ylabel("% Breached", fontsize=10, color=TEXT)
    ax1.set_title("Support Level Breach Rates After Gap-Up", fontsize=12, color=TEXT, fontweight="bold", pad=10)
    ax1.legend(fontsize=7, loc="upper left", facecolor=CARD, edgecolor=GRID, labelcolor=TEXT)
    ax1.set_ylim(0, 90)
    ax1.tick_params(colors=TEXT, labelsize=8)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.spines["left"].set_color(GRID)
    ax1.spines["bottom"].set_color(GRID)
    ax1.grid(axis="y", color=GRID, alpha=0.4, linewidth=0.5)

    # Add annotation
    ax1.annotate("Day 1 Low = strong support\n(holds 79-82%)",
                 xy=(4, 21), xytext=(2.5, 55),
                 fontsize=9, color=GREEN, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.5),
                 bbox=dict(boxstyle="round,pad=0.3", facecolor=BG, edgecolor=GREEN, alpha=0.8))

    # ---- ROW 2 RIGHT: Strategy performance table (3 columns: 1D, 5D, 10D) ----
    ax2 = fig.add_axes([0.55, 0.32, 0.4, 0.35])
    ax2.set_facecolor(CARD)
    ax2.axis("off")

    ax2.set_title("Pullback-Buy + 1 ATR Stop Performance", fontsize=12,
                   color=TEXT, fontweight="bold", pad=10)

    table_data = [
        ["", "Hold 1D", "Hold 5D", "Hold 10D"],
        ["Trades", "105", "105", "105"],
        ["Win Rate", "63.8%", "51.4%", "43.8%"],
        ["Stopped Out", "11.4%", "37.1%", "52.4%"],
        ["Mean Return", "+0.93%", "+1.15%", "+0.88%"],
        ["Avg Win", "+2.53%", "+5.12%", "+6.42%"],
        ["Avg Loss", "-1.89%", "-3.06%", "-3.44%"],
        ["Profit Factor", "2.37", "1.77", "1.45"],
        ["Sharpe Ratio", "4.95", "1.50", "0.74"],
        ["Cumulative", "+98.1%", "+120.4%", "+92.4%"],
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
                # Highlight the 1D column (best Sharpe)
                if col_i == 1 and row_i > 0:
                    color = WHITE
                    weight = "bold"
                else:
                    color = TEXT
                    weight = "normal"
                size = 10

            ha = "left" if col_i == 0 else "center"
            ax2.text(x_pos, y, cell, ha=ha, va="center", fontsize=size,
                     color=color, fontweight=weight, transform=ax2.transAxes)

        # Separator line after header
        if row_i == 0:
            ax2.plot([0.01, 0.99], [0.885, 0.885], color=GRID, linewidth=0.8,
                     transform=ax2.transAxes, clip_on=False)

    # Highlight box around 1D Sharpe "4.95"
    rect2 = mpatches.FancyBboxPatch(
        (0.16, 0.195), 0.22, 0.078,
        boxstyle="round,pad=0.01", facecolor="none",
        edgecolor=AMBER, linewidth=2, transform=ax2.transAxes,
    )
    ax2.add_patch(rect2)

    # ---- ROW 3: Strategy description + key insight ----
    # Strategy box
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

    fig.text(strat_x + 0.015, strat_y + strat_h - 0.015, "STRATEGY RULES",
             va="top", fontsize=11, fontweight="bold", color=CYAN)

    rules = [
        ("Setup:", "S&P 100 stock gaps up >3% on earnings, closes above open,"),
        ("", "volume >1.5x the 3-month average."),
        ("Entry:", "Buy at close on the first day that closes below the"),
        ("", "earnings Day 1 close but remains above the Day 1 low."),
        ("Stop:", "Entry price minus 1 ATR(14)."),
        ("Exit:", "Close of Day N after entry, or stop hit (whichever first)."),
        ("Returns:", "Close-to-close (buy at entry close, sell at exit close)."),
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
        edgecolor=GREEN, linewidth=2, transform=fig.transFigure,
    )
    fig.patches.append(rect4)

    fig.text(ins_x + 0.015, ins_y + ins_h - 0.015, "WHY THIS WORKS",
             va="top", fontsize=11, fontweight="bold", color=GREEN)

    insights = [
        "The Day 1 low is where institutions aggressively bought the",
        "earnings gap. This level holds as support 79-82% of the time.",
        "",
        "1-Day hold is the optimal duration: highest Sharpe (4.95),",
        "highest win rate (64%), and lowest stop-out rate (11%).",
        "",
        "The mean-reversion happens fast — most of the edge is captured",
        "on the very next day. Longer holds increase exposure to stop-",
        "outs without proportional improvement in returns.",
    ]
    for i, line in enumerate(insights):
        fig.text(ins_x + 0.015, ins_y + ins_h - 0.045 - i * 0.022,
                 line, fontsize=9, color=TEXT if line else DIM)

    # Footer
    fig.text(0.5, 0.008,
             "Data: SEC EDGAR + yfinance  |  S&P 100 by market cap  |  ~10 years per ticker  |  99 tickers, 3,896 quarterly earnings events",
             ha="center", fontsize=8, color=DIM)

    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, "earnings_gapup_strategy_slide.png")
    fig.savefig(path, dpi=150, facecolor=BG, bbox_inches="tight")
    print(f"Saved: {path}")
    plt.close(fig)


if __name__ == "__main__":
    draw_slide()
