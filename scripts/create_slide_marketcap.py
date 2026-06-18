"""Generate a presentation slide for market cap bucket analysis."""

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
BLUE = "#448AFF"


def draw_slide():
    fig = plt.figure(figsize=(20, 11.25), dpi=150)
    fig.patch.set_facecolor(BG)

    # ---- HEADER ----
    fig.text(0.5, 0.96, "Market Cap Analysis: Does the Edge Scale?",
             ha="center", va="top", fontsize=22, fontweight="bold", color=WHITE)
    fig.text(0.5, 0.925, "S&P 500 Pullback-Buy  |  1-Day Hold + 1 ATR Stop  |  387 Trades Across 176 Tickers",
             ha="center", va="top", fontsize=11, color=DIM)

    # ---- ROW 1: Performance by bucket bar chart ----
    ax1 = fig.add_axes([0.06, 0.58, 0.55, 0.30])
    ax1.set_facecolor(CARD)

    buckets = ["Mega\n>$200B", "Large\n$50-200B", "Mid\n$15-50B", "Small\n<$15B"]
    sharpes = [4.22, 1.50, 1.38, 1.41]
    win_rates = [59.4, 59.5, 49.7, 55.6]
    trades_n = [69, 121, 143, 54]
    colors = [GREEN, CYAN, AMBER, RED]

    x = np.arange(len(buckets))
    w = 0.35

    bars_s = ax1.bar(x - w / 2, sharpes, w, color=colors, alpha=0.85, label="Sharpe Ratio")
    bars_w = ax1.bar(x + w / 2, [wr / 10 for wr in win_rates], w,
                     color=colors, alpha=0.4, label="Win Rate / 10")

    for i, (bar, s, wr, n) in enumerate(zip(bars_s, sharpes, win_rates, trades_n)):
        ax1.text(bar.get_x() + bar.get_width() / 2, s + 0.15,
                 f"Sharpe {s:.2f}", ha="center", fontsize=8, color=colors[i], fontweight="bold")

    for i, (bar, wr, n) in enumerate(zip(bars_w, win_rates, trades_n)):
        ax1.text(bar.get_x() + bar.get_width() / 2, wr / 10 + 0.15,
                 f"WR {wr:.0f}%\n(n={n})", ha="center", fontsize=7, color=colors[i])

    ax1.axhline(0, color=TEXT, linewidth=0.5, alpha=0.3)
    ax1.set_xticks(x)
    ax1.set_xticklabels(buckets, fontsize=9, color=TEXT)
    ax1.set_ylabel("Sharpe / (Win Rate / 10)", fontsize=9, color=TEXT)
    ax1.set_title("Strategy Performance by Market Cap (Default Thresholds: Gap >3%, Vol >1.5x)",
                  fontsize=11, color=TEXT, fontweight="bold", pad=10)
    ax1.set_ylim(0, 7)
    ax1.tick_params(colors=TEXT, labelsize=8)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.spines["left"].set_color(GRID)
    ax1.spines["bottom"].set_color(GRID)
    ax1.grid(axis="y", color=GRID, alpha=0.4, linewidth=0.5)

    # ---- ROW 1 RIGHT: Key takeaway card ----
    tk_x = 0.65
    tk_y = 0.58
    tk_w = 0.32
    tk_h = 0.30
    rect_tk = mpatches.FancyBboxPatch(
        (tk_x, tk_y), tk_w, tk_h,
        boxstyle="round,pad=0.01", facecolor=CARD,
        edgecolor=GREEN, linewidth=2, transform=fig.transFigure,
    )
    fig.patches.append(rect_tk)

    fig.text(tk_x + 0.015, tk_y + tk_h - 0.015, "KEY FINDING",
             va="top", fontsize=11, fontweight="bold", color=GREEN)

    takeaway_lines = [
        "The edge exists across ALL market cap",
        "buckets, but is strongest in mega caps",
        "(Sharpe 4.22).",
        "",
        "Mega & Large caps drive the best risk-",
        "adjusted returns at default thresholds.",
        "",
        "Mid and Small caps benefit from tighter",
        "filters (see optimal thresholds below).",
        "",
        "No bucket needs to be excluded \u2014 just",
        "adjust thresholds for smaller stocks.",
    ]
    for i, line in enumerate(takeaway_lines):
        fig.text(tk_x + 0.015, tk_y + tk_h - 0.05 - i * 0.022,
                 line, fontsize=9, color=TEXT if line else DIM)

    # ---- ROW 2: Grid search results table ----
    ax2 = fig.add_axes([0.06, 0.08, 0.55, 0.42])
    ax2.set_facecolor(CARD)
    ax2.axis("off")

    ax2.set_title("Optimal Thresholds by Market Cap (1-Day Hold, Sharpe Ratio)",
                  fontsize=12, color=TEXT, fontweight="bold", pad=12)

    # Table: best params per bucket + comparison
    headers = ["", "Default\nGap>3% Vol>1.5x", "Best Combo\n(n\u226520)", "Improvement"]
    rows = [
        ["Mega (>$200B)", "Sharpe 4.22\nWR 59%, n=69", "Gap>5% Vol>1.5x\nSharpe 4.85, WR 62%", "\u2191 +0.63"],
        ["Large ($50-200B)", "Sharpe 1.50\nWR 60%, n=121", "Gap>7% Vol>3x\nSharpe 1.28, WR 68%", "\u2193 WR up,\nSharpe similar"],
        ["Mid ($15-50B)", "Sharpe 1.38\nWR 50%, n=143", "Gap>5% Vol>2x\nSharpe 2.09, WR 54%", "\u2191 +0.71"],
        ["Small (<$15B)", "Sharpe 1.41\nWR 56%, n=54", "Gap>7% Vol>1.5x\nSharpe 5.12, WR 70%", "\u2191 +3.71"],
    ]

    bucket_colors = [GREEN, CYAN, AMBER, RED]

    # Draw headers
    col_x = [0.02, 0.18, 0.50, 0.82]
    for ci, header in enumerate(headers):
        ax2.text(col_x[ci], 0.94, header, ha="left", va="top", fontsize=9,
                 color=CYAN, fontweight="bold", transform=ax2.transAxes,
                 linespacing=1.4)

    ax2.plot([0.01, 0.99], [0.87, 0.87], color=GRID, linewidth=0.8,
             transform=ax2.transAxes, clip_on=False)

    for ri, (row_data) in enumerate(rows):
        y_base = 0.78 - ri * 0.22

        # Bucket label
        ax2.text(col_x[0], y_base, row_data[0], ha="left", va="top",
                 fontsize=10, color=bucket_colors[ri], fontweight="bold",
                 transform=ax2.transAxes)

        # Default stats
        ax2.text(col_x[1], y_base, row_data[1], ha="left", va="top",
                 fontsize=9, color=TEXT, transform=ax2.transAxes, linespacing=1.4)

        # Best combo
        ax2.text(col_x[2], y_base, row_data[2], ha="left", va="top",
                 fontsize=9, color=WHITE, fontweight="bold",
                 transform=ax2.transAxes, linespacing=1.4)

        # Improvement
        imp_color = GREEN if row_data[3].startswith("\u2191") else AMBER
        ax2.text(col_x[3], y_base, row_data[3], ha="left", va="top",
                 fontsize=9, color=imp_color, fontweight="bold",
                 transform=ax2.transAxes, linespacing=1.4)

        if ri < len(rows) - 1:
            ax2.plot([0.01, 0.99], [y_base - 0.12, y_base - 0.12],
                     color=GRID, linewidth=0.5, alpha=0.5,
                     transform=ax2.transAxes, clip_on=False)

    # ---- ROW 2 RIGHT: Recommendation box ----
    rec_x = 0.65
    rec_y = 0.08
    rec_w = 0.32
    rec_h = 0.42
    rect_rec = mpatches.FancyBboxPatch(
        (rec_x, rec_y), rec_w, rec_h,
        boxstyle="round,pad=0.01", facecolor=CARD,
        edgecolor=AMBER, linewidth=2, transform=fig.transFigure,
    )
    fig.patches.append(rect_rec)

    fig.text(rec_x + 0.015, rec_y + rec_h - 0.015, "RECOMMENDED THRESHOLDS",
             va="top", fontsize=11, fontweight="bold", color=AMBER)

    recs = [
        ("Mega (>$200B):", GREEN, "Gap >5%, Vol >1.5x"),
        ("", DIM, "Sharpe 4.85  |  Best risk-adjusted"),
        ("", DIM, ""),
        ("Large ($50-200B):", CYAN, "Gap >3%, Vol >1.5x"),
        ("", DIM, "Sharpe 1.50  |  Default works well"),
        ("", DIM, ""),
        ("Mid ($15-50B):", AMBER, "Gap >5%, Vol >2.0x"),
        ("", DIM, "Sharpe 2.09  |  +51% improvement"),
        ("", DIM, ""),
        ("Small (<$15B):", RED, "Gap >7%, Vol >1.5x"),
        ("", DIM, "Sharpe 5.12  |  Needs larger gaps"),
        ("", DIM, ""),
        ("", DIM, ""),
        ("OR SIMPLIFIED:", WHITE, ""),
        ("", TEXT, "Use Gap >5%, Vol >1.5x across"),
        ("", TEXT, "all market caps for a robust,"),
        ("", TEXT, "unified filter."),
    ]

    for i, (label, color, detail) in enumerate(recs):
        y_pos = rec_y + rec_h - 0.05 - i * 0.022
        if label:
            fig.text(rec_x + 0.015, y_pos, label, fontsize=9,
                     fontweight="bold", color=color)
            fig.text(rec_x + 0.165, y_pos, detail, fontsize=9, color=TEXT)
        elif detail:
            fig.text(rec_x + 0.015, y_pos, detail, fontsize=9, color=color)

    # Footer
    fig.text(0.5, 0.01,
             "Data: yfinance  |  S&P 500  |  Market caps as of June 2025  |  176 tickers with pullback trades",
             ha="center", fontsize=8, color=DIM)

    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, "sp500_marketcap_analysis_slide.png")
    fig.savefig(path, dpi=150, facecolor=BG, bbox_inches="tight")
    print(f"Saved: {path}")
    plt.close(fig)


if __name__ == "__main__":
    draw_slide()
