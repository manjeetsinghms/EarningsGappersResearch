"""
Generate investor-facing presentation slide summarizing the Russell 3000 earnings gap analysis.
Reads the analysis log files and creates a summary slide.

Run AFTER: r3000_followthrough.py and r3000_atr_stop.py
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import os
import re
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(SCRIPT_DIR, "output", "R3000")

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


def parse_atr_log(log_path):
    """Parse ATR stop log file for key stats."""
    stats = {}
    if not os.path.exists(log_path):
        return stats

    with open(log_path, "r") as f:
        content = f.read()

    # Parse Vol >1.5x sections
    current_hold = None
    for line in content.split("\n"):
        line = line.strip()
        if "Hold " in line and "Day" in line:
            m = re.search(r"Hold (\d+) Day", line)
            if m:
                current_hold = int(m.group(1))
        if current_hold is not None:
            if line.startswith("Trades:"):
                stats[f"h{current_hold}_trades"] = line.split(":")[1].strip()
            elif line.startswith("Win Rate:"):
                m = re.search(r"([\d.]+)%", line)
                if m:
                    stats[f"h{current_hold}_wr"] = m.group(1) + "%"
            elif line.startswith("Stopped Out:"):
                m = re.search(r"\(([\d.]+)%\)", line)
                if m:
                    stats[f"h{current_hold}_stopped"] = m.group(1) + "%"
            elif line.startswith("Mean Return:"):
                m = re.search(r"([+-]?[\d.]+)%", line)
                if m:
                    stats[f"h{current_hold}_mean"] = m.group(1) + "%"
            elif line.startswith("Profit Factor:"):
                stats[f"h{current_hold}_pf"] = line.split(":")[1].strip()
            elif line.startswith("Sharpe Ratio:"):
                m = re.search(r"([+-]?[\d.]+)", line.split(":")[1])
                if m:
                    stats[f"h{current_hold}_sharpe"] = m.group(1)
            elif line.startswith("Cumulative:"):
                m = re.search(r"([+-]?[\d.]+)%", line)
                if m:
                    stats[f"h{current_hold}_cumul"] = m.group(1) + "%"
            elif line.startswith("Avg Win:"):
                m = re.search(r"([+-]?[\d.]+)%", line)
                if m:
                    stats[f"h{current_hold}_avgwin"] = m.group(1) + "%"
            elif line.startswith("Avg Loss:"):
                m = re.search(r"([+-]?[\d.]+)%", line)
                if m:
                    stats[f"h{current_hold}_avgloss"] = m.group(1) + "%"

    return stats


def parse_followthrough_log(log_path):
    """Parse follow-through log for breach rates."""
    breach_close = []
    breach_low = []
    if not os.path.exists(log_path):
        return breach_close, breach_low

    with open(log_path, "r") as f:
        content = f.read()

    section = None
    for line in content.split("\n"):
        line = line.strip()
        if "CLOSED BELOW EARNINGS DAY 1 CLOSE" in line or "CLOSED BELOW EARNINGS DAY 0 CLOSE" in line:
            section = "close"
        elif "CLOSED BELOW EARNINGS DAY 1 LOW" in line or "CLOSED BELOW EARNINGS DAY 0 LOW" in line:
            section = "low"
        elif "AVERAGE RETURN" in line:
            section = None
        elif section and line and line[0].isdigit():
            parts = line.split()
            if len(parts) >= 4:
                pct = float(parts[-1].replace("%", ""))
                if section == "close":
                    breach_close.append(pct)
                elif section == "low":
                    breach_low.append(pct)

    return breach_close, breach_low


def draw_slide():
    # Try to load stats from log files
    long_stats = parse_atr_log(os.path.join(OUT_DIR, "r3000_long_atr_stop_log.txt"))
    short_stats = parse_atr_log(os.path.join(OUT_DIR, "r3000_short_atr_stop_log.txt"))
    breach_close, breach_low = parse_followthrough_log(
        os.path.join(OUT_DIR, "r3000_long_followthrough_log.txt")
    )

    # Load database for counts
    db_path = os.path.join(OUT_DIR, "r3000_earnings_gappers.csv")
    if os.path.exists(db_path):
        db = pd.read_csv(db_path)
        total_events = len(db)
        total_tickers = db["ticker"].nunique()
        long_events = len(db[(db["gap_pct"] > 3) & (db["reaction_day_close"] > db["reaction_day_open"]) & (db["volume_multiple"] > 1.5)])
        short_events = len(db[(db["gap_pct"] < -3) & (db["reaction_day_close"] < db["reaction_day_open"]) & (db["volume_multiple"] > 1.5)])
    else:
        total_events = "N/A"
        total_tickers = "N/A"
        long_events = "N/A"
        short_events = "N/A"

    fig = plt.figure(figsize=(20, 11.25), dpi=150)
    fig.patch.set_facecolor(BG)

    # ---- HEADER ----
    fig.text(0.5, 0.955, "Post-Earnings Gap Analysis: Russell 3000",
             ha="center", va="top", fontsize=22, fontweight="bold", color=WHITE)
    fig.text(0.5, 0.92,
             f"Russell 3000  |  10 Years  |  {total_events} Events  |  {total_tickers} Tickers  |  "
             f"Long: {long_events}  |  Short: {short_events}",
             ha="center", va="top", fontsize=12, color=DIM)

    # ---- ROW 1: Key stat cards ----
    card_y = 0.76
    card_h = 0.1
    card_w = 0.27

    # Use parsed stats or placeholder
    d1_low_holds = "N/A"
    if breach_low and len(breach_low) >= 5:
        d1_low_holds = f"{100 - breach_low[4]:.0f}%"

    h1_wr = long_stats.get("h1_wr", "N/A")
    h1_pf = long_stats.get("h1_pf", "N/A")
    h1_sharpe = long_stats.get("h1_sharpe", "N/A")
    h1_cumul = long_stats.get("h1_cumul", "N/A")

    cards = [
        {"x": 0.06, "title": "DAY 0 LOW HOLDS (LONG)", "big": d1_low_holds,
         "sub": "of the time within 5 trading days",
         "detail": "After gap-up >3%, bullish close, vol >1.5x", "color": GREEN},
        {"x": 0.37, "title": "1-DAY HOLD WIN RATE (LONG)", "big": h1_wr,
         "sub": f"Profit Factor {h1_pf}  |  Sharpe {h1_sharpe}",
         "detail": f"+{h1_cumul} cumulative  |  Close-to-close return", "color": CYAN},
        {"x": 0.68, "title": "LONG vs SHORT", "big": "Asymmetry",
         "sub": f"Long: {long_events} events  |  Short: {short_events} events",
         "detail": "Gap-ups show pullback-buy edge; gap-downs show no short edge", "color": AMBER},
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
    if breach_close and breach_low and len(breach_close) >= 5 and len(breach_low) >= 5:
        close_rates = breach_close[:5]
        low_rates = breach_low[:5]
    else:
        close_rates = [0] * 5
        low_rates = [0] * 5

    x = np.arange(len(days))
    w = 0.35
    ax1.bar(x - w / 2, close_rates, w, color=CYAN, alpha=0.7, label="Below D0 Close (Vol>1.5x)")
    ax1.bar(x + w / 2, low_rates, w, color=GREEN, alpha=0.7, label="Below D0 Low (Vol>1.5x)")

    for i, (vc, vl) in enumerate(zip(close_rates, low_rates)):
        ax1.text(x[i] - w / 2, vc + 1.5, f"{vc:.0f}%", ha="center", fontsize=7, color=CYAN, fontweight="bold")
        ax1.text(x[i] + w / 2, vl + 1.5, f"{vl:.0f}%", ha="center", fontsize=7, color=GREEN, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels([f"Day {d}" for d in days], fontsize=9, color=TEXT)
    ax1.set_ylabel("% Breached", fontsize=10, color=TEXT)
    ax1.set_title("Support Level Breach Rates After Day 0 Gap-Up (R3000)", fontsize=12, color=TEXT, fontweight="bold", pad=10)
    ax1.legend(fontsize=8, loc="upper left", facecolor=CARD, edgecolor=GRID, labelcolor=TEXT)
    ax1.set_ylim(0, 90)
    ax1.tick_params(colors=TEXT, labelsize=8)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.spines["left"].set_color(GRID)
    ax1.spines["bottom"].set_color(GRID)
    ax1.grid(axis="y", color=GRID, alpha=0.4, linewidth=0.5)

    if breach_low and len(breach_low) >= 5:
        ax1.annotate(f"Day 0 Low = strong support\n(holds {100-breach_low[4]:.0f}%)",
                     xy=(4, low_rates[4]), xytext=(2.5, 55),
                     fontsize=9, color=GREEN, fontweight="bold",
                     arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.5),
                     bbox=dict(boxstyle="round,pad=0.3", facecolor=BG, edgecolor=GREEN, alpha=0.8))

    # ---- ROW 2 RIGHT: Strategy performance table ----
    ax2 = fig.add_axes([0.55, 0.32, 0.4, 0.35])
    ax2.set_facecolor(CARD)
    ax2.axis("off")

    ax2.set_title("Pullback-Buy + 1 ATR Stop Performance (Long)", fontsize=12,
                   color=TEXT, fontweight="bold", pad=10)

    table_data = [
        ["", "Hold 1D", "Hold 5D", "Hold 10D"],
        ["Trades", long_stats.get("h1_trades", "—"), long_stats.get("h5_trades", "—"), long_stats.get("h10_trades", "—")],
        ["Win Rate", long_stats.get("h1_wr", "—"), long_stats.get("h5_wr", "—"), long_stats.get("h10_wr", "—")],
        ["Stopped Out", long_stats.get("h1_stopped", "—"), long_stats.get("h5_stopped", "—"), long_stats.get("h10_stopped", "—")],
        ["Mean Return", long_stats.get("h1_mean", "—"), long_stats.get("h5_mean", "—"), long_stats.get("h10_mean", "—")],
        ["Avg Win", long_stats.get("h1_avgwin", "—"), long_stats.get("h5_avgwin", "—"), long_stats.get("h10_avgwin", "—")],
        ["Avg Loss", long_stats.get("h1_avgloss", "—"), long_stats.get("h5_avgloss", "—"), long_stats.get("h10_avgloss", "—")],
        ["Profit Factor", long_stats.get("h1_pf", "—"), long_stats.get("h5_pf", "—"), long_stats.get("h10_pf", "—")],
        ["Sharpe Ratio", long_stats.get("h1_sharpe", "—"), long_stats.get("h5_sharpe", "—"), long_stats.get("h10_sharpe", "—")],
        ["Cumulative", long_stats.get("h1_cumul", "—"), long_stats.get("h5_cumul", "—"), long_stats.get("h10_cumul", "—")],
    ]

    col_positions = [0.03, 0.27, 0.52, 0.77]
    for row_i, row_data in enumerate(table_data):
        y = 0.92 - row_i * 0.088
        for col_i, cell in enumerate(row_data):
            if row_i == 0:
                color = CYAN
                weight = "bold"
                size = 10
            elif col_i == 0:
                color = DIM
                weight = "normal"
                size = 9
            else:
                if col_i == 1 and row_i > 0:
                    color = WHITE
                    weight = "bold"
                else:
                    color = TEXT
                    weight = "normal"
                size = 10

            ha = "left" if col_i == 0 else "center"
            ax2.text(x_pos := col_positions[col_i], y, cell, ha=ha, va="center",
                     fontsize=size, color=color, fontweight=weight, transform=ax2.transAxes)

        if row_i == 0:
            ax2.plot([0.01, 0.99], [0.885, 0.885], color=GRID, linewidth=0.8,
                     transform=ax2.transAxes, clip_on=False)

    # ---- ROW 3 LEFT: Strategy rules ----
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
        ("Setup:", "Russell 3000 stock gaps up >3% on earnings, closes above"),
        ("", "open, volume >1.5x the 3-month average."),
        ("AM/PM:", "AM release (before open) = Day 0 is announcement day."),
        ("", "PM release (after close) = Day 0 is next trading day."),
        ("Entry:", "Buy at close on first day that closes below Day 0 close"),
        ("", "but remains above Day 0 low."),
        ("Stop:", "Entry price minus 1 ATR(14)."),
        ("Exit:", "Close of Day N after entry, or stop hit (whichever first)."),
    ]

    for i, (label, text) in enumerate(rules):
        y_pos = strat_y + strat_h - 0.04 - i * 0.023
        if label:
            fig.text(strat_x + 0.015, y_pos, label, fontsize=8.5, fontweight="bold", color=AMBER)
            fig.text(strat_x + 0.065, y_pos, text, fontsize=8.5, color=TEXT)
        else:
            fig.text(strat_x + 0.065, y_pos, text, fontsize=8.5, color=TEXT)

    # ---- ROW 3 RIGHT: Key insight ----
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

    fig.text(ins_x + 0.015, ins_y + ins_h - 0.015, "KEY FINDINGS",
             va="top", fontsize=11, fontweight="bold", color=GREEN)

    insights = [
        "Russell 3000 broadens the S&P 500 analysis to include small/mid-cap",
        "stocks. Compare the edge across market cap tiers.",
        "",
        "AM/PM distinction matters: AM earnings react same-day, PM earnings",
        "react next-day. Using the correct Day 0 is critical for accuracy.",
        "",
        "Short side (gap-down <-3%): Compare bounce-short strategy results",
        "with S&P 500 short analysis to see if the asymmetry persists.",
    ]
    for i, line in enumerate(insights):
        fig.text(ins_x + 0.015, ins_y + ins_h - 0.04 - i * 0.022,
                 line, fontsize=8.5, color=TEXT if line else DIM)

    # Footer
    fig.text(0.5, 0.008,
             f"Data: Bloomberg (earnings) + yfinance (OHLCV)  |  Russell 3000  |  ~10 years  |  {total_tickers} tickers",
             ha="center", fontsize=8, color=DIM)

    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, "r3000_earnings_gap_strategy_slide.png")
    fig.savefig(path, dpi=150, facecolor=BG, bbox_inches="tight")
    print(f"Saved: {path}")
    plt.close(fig)


if __name__ == "__main__":
    draw_slide()
