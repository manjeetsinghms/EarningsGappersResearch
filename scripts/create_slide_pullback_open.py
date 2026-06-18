"""Generate stats slide and equity curve for the D2/D3 pullback-to-D1-open strategy.

System B: Mega+Large caps, gap>3%, vol>1.5x, bullish D1 close.
Filters: D1 range < 2.5x ATR, D1 close in top 67% of range, volume < 4x.
Entry: Buy at D1 open on D2/D3 pullback. Stop: D1 low - 0.5 ATR. Exit: day's close.
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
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


def load_system_b():
    df = pd.read_csv(os.path.join(OUT_DIR, "pullback_to_open_trades.csv"))
    ml = df[df["group"] == "Mega/Large"].copy()
    ml["d1_body_vs_range"] = (ml["d1_close"] - ml["d1_open"]) / ml["d1_range"]
    ml["d1_upper_wick_pct"] = (ml["d1_high"] - ml["d1_close"]) / ml["d1_range"]
    sysB = ml[
        (ml["d1_range_vs_atr"] < 2.5)
        & (ml["close_position"] >= 0.333)
        & (ml["vol_mult"] < 4.0)
    ].copy()
    sysB = sysB.sort_values("trigger_date").reset_index(drop=True)
    sysB["cum_r"] = sysB["r_mult"].cumsum()
    sysB["cum_pct"] = sysB["ret_pct"].cumsum()
    return sysB


def draw_stats_slide(sysB):
    fig = plt.figure(figsize=(20, 11.25), dpi=150)
    fig.patch.set_facecolor(BG)

    n = len(sysB)
    wins = sysB[sysB["r_mult"] > 0]
    losses = sysB[sysB["r_mult"] <= 0]
    nw = len(wins)
    nl = len(losses)
    wr = nw / n * 100
    avg_r = sysB["r_mult"].mean()
    cum_r = sysB["r_mult"].sum()
    cum_pct = sysB["ret_pct"].sum()
    stopped = sysB["stopped"].sum()
    gw = wins["r_mult"].sum()
    gl = abs(losses["r_mult"].sum())
    pf = gw / gl if gl > 0 else float("inf")
    std_r = sysB["r_mult"].std()
    sharpe = avg_r / std_r * (n ** 0.5) if std_r > 0 else 0
    peak = sysB["cum_r"].cummax()
    max_dd = (sysB["cum_r"] - peak).min()

    # ---- HEADER ----
    fig.text(0.5, 0.96, "Pullback-to-D1-Open Strategy: Day 2/3 Mean Reversion",
             ha="center", va="top", fontsize=22, fontweight="bold", color=WHITE)
    fig.text(0.5, 0.925,
             "S&P 500 Mega + Large Cap  |  Gap >3%  |  Vol >1.5x  |  Bullish D1 Close  |  "
             f"{n} Trades  |  2020-2026",
             ha="center", va="top", fontsize=10, color=DIM)

    # ---- ROW 1: Headline stat cards ----
    card_y = 0.78
    card_h = 0.10
    card_w = 0.20

    cards = [
        {"x": 0.04, "title": "WIN RATE", "value": f"{wr:.1f}%",
         "sub": f"{nw} / {n} trades", "color": GREEN},
        {"x": 0.26, "title": "AVG R-MULTIPLE", "value": f"{avg_r:+.3f}R",
         "sub": f"Win: +{wins['r_mult'].mean():.2f}R  |  Loss: {losses['r_mult'].mean():.2f}R",
         "color": GREEN},
        {"x": 0.48, "title": "CUMULATIVE R", "value": f"{cum_r:+.1f}R",
         "sub": f"Max DD: {max_dd:.1f}R  |  Stopped: {int(stopped)}/{n} ({stopped/n*100:.0f}%)",
         "color": CYAN},
        {"x": 0.70, "title": "R-SHARPE / PF", "value": f"{sharpe:.2f}",
         "sub": f"Profit Factor: {pf:.2f}  |  Cum: {cum_pct:+.1f}%",
         "color": CYAN},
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
                 ha="center", va="center", fontsize=22, fontweight="bold", color=WHITE)
        fig.text(c["x"] + card_w / 2, card_y + 0.018, c["sub"],
                 ha="center", va="center", fontsize=7.5, color=DIM)

    # ---- ROW 2 LEFT: Strategy rules card ----
    strat_x, strat_y, strat_w, strat_h = 0.04, 0.38, 0.42, 0.32
    rect_s = mpatches.FancyBboxPatch(
        (strat_x, strat_y), strat_w, strat_h,
        boxstyle="round,pad=0.01", facecolor=CARD,
        edgecolor=GRID, linewidth=1, transform=fig.transFigure,
    )
    fig.patches.append(rect_s)

    fig.text(strat_x + 0.015, strat_y + strat_h - 0.015, "STRATEGY RULES",
             va="top", fontsize=11, fontweight="bold", color=CYAN)

    rules = [
        ("Universe:", "S&P 500 Mega (>$200B) and Large ($50-200B) cap stocks."),
        ("Setup:", "Earnings gap-up >3%, volume >1.5x avg, D1 closes bullish."),
        ("Filters:", "D1 range < 2.5x pre-earnings ATR(14),"),
        ("", "D1 close in top 67% of day's range, volume < 4x avg."),
        ("Entry:", "Limit buy at D1 open price — triggered when D2 or D3"),
        ("", "low reaches D1 open (whichever day triggers first)."),
        ("Stop:", "D1 low minus 0.5 x ATR(14). Hard stop, exit at stop price."),
        ("Exit:", "Close of the trigger day (same-day exit)."),
        ("Sizing:", "R-normalized — risk 1R per trade (entry to stop distance)."),
    ]

    for i, (label, text) in enumerate(rules):
        y_pos = strat_y + strat_h - 0.048 - i * 0.028
        if label:
            fig.text(strat_x + 0.015, y_pos, label, fontsize=9, fontweight="bold", color=AMBER)
            fig.text(strat_x + 0.085, y_pos, text, fontsize=9, color=TEXT)
        else:
            fig.text(strat_x + 0.085, y_pos, text, fontsize=9, color=TEXT)

    # ---- ROW 2 RIGHT: Yearly breakdown table ----
    ax_tbl = fig.add_axes([0.52, 0.38, 0.44, 0.32])
    ax_tbl.set_facecolor(CARD)
    ax_tbl.axis("off")

    ax_tbl.set_title("Yearly Performance Breakdown", fontsize=12,
                      color=TEXT, fontweight="bold", pad=10)

    sysB["year"] = pd.to_datetime(sysB["trigger_date"]).dt.year
    yearly = sysB.groupby("year").agg(
        trades=("r_mult", "count"),
        wins=("r_mult", lambda x: (x > 0).sum()),
        cum_r=("r_mult", "sum"),
        cum_pct=("ret_pct", "sum"),
        stopped=("stopped", "sum"),
    ).reset_index()
    yearly["wr"] = yearly["wins"] / yearly["trades"] * 100

    headers = ["Year", "Trades", "Wins", "WR", "Cum R", "Cum %", "Stopped"]
    col_x = [0.02, 0.14, 0.26, 0.38, 0.54, 0.72, 0.88]

    for ci, h in enumerate(headers):
        ax_tbl.text(col_x[ci], 0.92, h, ha="left" if ci == 0 else "center",
                    va="center", fontsize=9, fontweight="bold", color=CYAN,
                    transform=ax_tbl.transAxes)

    ax_tbl.plot([0.0, 1.0], [0.85, 0.85], color=GRID, linewidth=0.8,
                transform=ax_tbl.transAxes, clip_on=False)

    for ri, (_, row) in enumerate(yearly.iterrows()):
        y = 0.78 - ri * 0.10
        r_color = GREEN if row["cum_r"] > 0 else RED
        vals = [
            (str(int(row["year"])), TEXT, "left"),
            (str(int(row["trades"])), TEXT, "center"),
            (str(int(row["wins"])), TEXT, "center"),
            (f"{row['wr']:.0f}%", GREEN if row["wr"] >= 50 else AMBER, "center"),
            (f"{row['cum_r']:+.1f}R", r_color, "center"),
            (f"{row['cum_pct']:+.1f}%", r_color, "center"),
            (str(int(row["stopped"])), TEXT, "center"),
        ]
        for ci, (val, color, ha) in enumerate(vals):
            ax_tbl.text(col_x[ci], y, val, ha=ha, va="center", fontsize=9.5,
                        color=color, fontweight="bold" if ci >= 3 else "normal",
                        transform=ax_tbl.transAxes)

    # Totals row
    y_tot = 0.78 - len(yearly) * 0.10 - 0.03
    ax_tbl.plot([0.0, 1.0], [y_tot + 0.04, y_tot + 0.04], color=GRID, linewidth=0.8,
                transform=ax_tbl.transAxes, clip_on=False)
    tots = [
        ("TOTAL", WHITE, "left"),
        (str(n), WHITE, "center"),
        (str(nw), WHITE, "center"),
        (f"{wr:.0f}%", GREEN, "center"),
        (f"{cum_r:+.1f}R", GREEN, "center"),
        (f"{cum_pct:+.1f}%", GREEN, "center"),
        (str(int(stopped)), WHITE, "center"),
    ]
    for ci, (val, color, ha) in enumerate(tots):
        ax_tbl.text(col_x[ci], y_tot, val, ha=ha, va="center", fontsize=10,
                    color=color, fontweight="bold", transform=ax_tbl.transAxes)

    # ---- ROW 3 LEFT: Per-bucket breakdown ----
    ax_bkt = fig.add_axes([0.04, 0.04, 0.25, 0.28])
    ax_bkt.set_facecolor(CARD)
    ax_bkt.axis("off")

    ax_bkt.set_title("By Market Cap", fontsize=11, color=TEXT, fontweight="bold", pad=8)

    bkt_headers = ["Bucket", "n", "WR", "Avg R", "Cum R"]
    bkt_col_x = [0.02, 0.28, 0.46, 0.68, 0.88]

    for ci, h in enumerate(bkt_headers):
        ax_bkt.text(bkt_col_x[ci], 0.88, h, ha="left" if ci == 0 else "center",
                    va="center", fontsize=9, fontweight="bold", color=CYAN,
                    transform=ax_bkt.transAxes)

    ax_bkt.plot([0.0, 1.0], [0.80, 0.80], color=GRID, linewidth=0.8,
                transform=ax_bkt.transAxes, clip_on=False)

    for ri, b in enumerate(["Mega", "Large"]):
        sub = sysB[sysB["bucket"] == b]
        sn = len(sub)
        sw = (sub["r_mult"] > 0).sum()
        y = 0.65 - ri * 0.25
        bcolor = GREEN if sub["r_mult"].mean() > 0 else RED
        vals = [
            (b, AMBER, "left"),
            (str(sn), TEXT, "center"),
            (f"{sw}/{sn} = {sw/sn*100:.0f}%", GREEN if sw/sn >= 0.5 else AMBER, "center"),
            (f"{sub['r_mult'].mean():+.3f}", bcolor, "center"),
            (f"{sub['r_mult'].sum():+.1f}", bcolor, "center"),
        ]
        for ci, (val, color, ha) in enumerate(vals):
            ax_bkt.text(bkt_col_x[ci], y, val, ha=ha, va="center", fontsize=10,
                        color=color, fontweight="bold", transform=ax_bkt.transAxes)

    # ---- ROW 3 CENTER: R-mult distribution histogram ----
    ax_hist = fig.add_axes([0.34, 0.04, 0.28, 0.28])
    ax_hist.set_facecolor(CARD)

    r_vals = sysB["r_mult"].values
    bins = np.arange(-1.2, 2.2, 0.2)
    colors_hist = [GREEN if b >= 0 else RED for b in bins[:-1]]
    counts, _, patches = ax_hist.hist(r_vals, bins=bins, color=GREEN, alpha=0.8, edgecolor=BG)
    for patch, b_left in zip(patches, bins[:-1]):
        if b_left < 0:
            patch.set_facecolor(RED)
            patch.set_alpha(0.7)

    ax_hist.set_title("R-Multiple Distribution", fontsize=11, color=TEXT, fontweight="bold", pad=8)
    ax_hist.set_xlabel("R-Multiple", fontsize=9, color=TEXT)
    ax_hist.set_ylabel("Count", fontsize=9, color=TEXT)
    ax_hist.axvline(x=0, color=WHITE, linewidth=0.8, linestyle="--", alpha=0.5)
    ax_hist.axvline(x=avg_r, color=CYAN, linewidth=1.5, linestyle="-", alpha=0.8)
    ax_hist.text(avg_r + 0.05, ax_hist.get_ylim()[1] * 0.9, f"Avg\n{avg_r:+.3f}R",
                 fontsize=8, color=CYAN, fontweight="bold")
    ax_hist.tick_params(colors=TEXT, labelsize=8)
    ax_hist.spines["top"].set_visible(False)
    ax_hist.spines["right"].set_visible(False)
    ax_hist.spines["left"].set_color(GRID)
    ax_hist.spines["bottom"].set_color(GRID)

    # ---- ROW 3 RIGHT: Key findings ----
    ins_x, ins_y, ins_w, ins_h = 0.67, 0.04, 0.30, 0.28
    rect_ins = mpatches.FancyBboxPatch(
        (ins_x, ins_y), ins_w, ins_h,
        boxstyle="round,pad=0.01", facecolor=CARD,
        edgecolor=CYAN, linewidth=2, transform=fig.transFigure,
    )
    fig.patches.append(rect_ins)

    fig.text(ins_x + 0.015, ins_y + ins_h - 0.015, "KEY FINDINGS",
             va="top", fontsize=11, fontweight="bold", color=CYAN)

    findings = [
        (GREEN, "D1 open = strong support level."),
        (TEXT, "82% of D2 bars close above D1 open after"),
        (TEXT, "qualifying earnings gaps."),
        ("", ""),
        (GREEN, "Only 9% stopped out."),
        (TEXT, "D1 low - 0.5 ATR rarely breached; tight risk."),
        ("", ""),
        (AMBER, "Filters remove noise:"),
        (TEXT, "Range<2.5x ATR excludes exhaustion bars."),
        (TEXT, "Vol<4x removes blow-off volume."),
        (TEXT, "Close in top 67% confirms bullish intent."),
    ]

    for i, (color, text) in enumerate(findings):
        if not text:
            continue
        y_pos = ins_y + ins_h - 0.042 - i * 0.022
        fig.text(ins_x + 0.015, y_pos, text, fontsize=8.5, color=color,
                 fontweight="bold" if color in (GREEN, AMBER, RED) else "normal")

    # ---- FOOTER ----
    fig.text(0.5, 0.008,
             "Data: yfinance  |  S&P 500 Mega+Large  |  Gap>3%, Vol>1.5x, Bullish Close  |  "
             "ATR(14) = 14 pre-earnings trading days  |  Stop = D1 Low - 0.5 ATR",
             ha="center", fontsize=8, color=DIM)

    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, "pullback_open_stats_slide.png")
    fig.savefig(path, dpi=150, facecolor=BG, bbox_inches="tight")
    print(f"Saved: {path}")
    plt.close(fig)


def draw_equity_curve(sysB):
    fig = plt.figure(figsize=(20, 11.25), dpi=150)
    fig.patch.set_facecolor(BG)

    n = len(sysB)
    wins = sysB[sysB["r_mult"] > 0]
    losses = sysB[sysB["r_mult"] <= 0]
    nw = len(wins)
    wr = nw / n * 100
    avg_r = sysB["r_mult"].mean()
    cum_r = sysB["r_mult"].sum()
    std_r = sysB["r_mult"].std()
    sharpe = avg_r / std_r * (n ** 0.5) if std_r > 0 else 0
    peak = sysB["cum_r"].cummax()
    dd = sysB["cum_r"] - peak
    max_dd = dd.min()

    # ---- HEADER ----
    fig.text(0.5, 0.96, "Pullback-to-D1-Open: Equity Curve (R-Normalized)",
             ha="center", va="top", fontsize=22, fontweight="bold", color=WHITE)
    fig.text(0.5, 0.925,
             f"S&P 500 Mega + Large  |  {n} Trades  |  R-Sharpe {sharpe:.2f}  |  "
             f"Cum R {cum_r:+.1f}  |  Max DD {max_dd:.1f}R  |  WR {wr:.0f}%",
             ha="center", va="top", fontsize=10, color=DIM)

    # ---- EQUITY CURVE ----
    ax = fig.add_axes([0.06, 0.32, 0.88, 0.55])
    ax.set_facecolor(CARD)

    x = np.arange(n)
    cum = sysB["cum_r"].values

    # Color segments green/red based on whether each trade was a win
    for i in range(1, n):
        color = GREEN if sysB.iloc[i]["r_mult"] > 0 else RED
        ax.plot([x[i-1], x[i]], [cum[i-1], cum[i]], color=color, linewidth=1.8, alpha=0.85)

    # Overlay smooth line
    ax.plot(x, cum, color=CYAN, linewidth=2.2, alpha=0.6)

    # Zero line
    ax.axhline(y=0, color=DIM, linewidth=0.8, linestyle="--", alpha=0.5)

    # Peak line
    ax.plot(x, peak.values, color=AMBER, linewidth=1, linestyle=":", alpha=0.5, label="Peak")

    # Drawdown shading
    ax.fill_between(x, cum, peak.values, where=cum < peak.values,
                    color=RED, alpha=0.1)

    # Annotate max DD
    dd_idx = dd.values.argmin()
    ax.annotate(f"Max DD: {max_dd:.1f}R",
                xy=(dd_idx, cum[dd_idx]), xytext=(dd_idx + 5, cum[dd_idx] - 1.5),
                fontsize=9, color=RED, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=RED, lw=1.5),
                bbox=dict(boxstyle="round,pad=0.3", facecolor=BG, edgecolor=RED, alpha=0.8))

    # Annotate final value
    ax.annotate(f"{cum_r:+.1f}R",
                xy=(n-1, cum[-1]), xytext=(n-4, cum[-1] + 1.5),
                fontsize=12, color=CYAN, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.3", facecolor=BG, edgecolor=CYAN, alpha=0.8))

    # Year dividers
    sysB_dates = pd.to_datetime(sysB["trigger_date"])
    prev_year = None
    for i, dt in enumerate(sysB_dates):
        if prev_year is not None and dt.year != prev_year:
            ax.axvline(x=i, color=GRID, linewidth=0.6, linestyle="--", alpha=0.4)
            ax.text(i, ax.get_ylim()[0] + 0.3, str(dt.year), fontsize=8, color=DIM,
                    ha="center")
        prev_year = dt.year
    # First year label
    ax.text(0, ax.get_ylim()[0] + 0.3, str(sysB_dates.iloc[0].year), fontsize=8,
            color=DIM, ha="center")

    ax.set_xlabel("Trade #", fontsize=10, color=TEXT)
    ax.set_ylabel("Cumulative R-Multiple", fontsize=10, color=TEXT)
    ax.tick_params(colors=TEXT, labelsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(GRID)
    ax.grid(axis="y", color=GRID, alpha=0.3, linewidth=0.5)

    # ---- BOTTOM: Trade markers (win/loss dots) ----
    ax2 = fig.add_axes([0.06, 0.12, 0.88, 0.14])
    ax2.set_facecolor(CARD)

    r_vals = sysB["r_mult"].values
    colors_dots = [GREEN if r > 0 else RED for r in r_vals]
    ax2.bar(x, r_vals, color=colors_dots, alpha=0.7, width=0.8)
    ax2.axhline(y=0, color=DIM, linewidth=0.8, alpha=0.5)
    ax2.axhline(y=avg_r, color=CYAN, linewidth=1, linestyle="--", alpha=0.6)
    ax2.text(n + 1, avg_r, f"Avg: {avg_r:+.3f}R", fontsize=8, color=CYAN,
             va="center", fontweight="bold")

    ax2.set_xlabel("Trade #", fontsize=9, color=TEXT)
    ax2.set_ylabel("R per Trade", fontsize=9, color=TEXT)
    ax2.tick_params(colors=TEXT, labelsize=8)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.spines["left"].set_color(GRID)
    ax2.spines["bottom"].set_color(GRID)

    # ---- FOOTER ----
    fig.text(0.5, 0.008,
             "Entry: D1 open on D2/D3 pullback  |  Stop: D1 low - 0.5 ATR  |  "
             "Exit: trigger day close  |  Filters: range<2.5x ATR, close top 67%, vol<4x",
             ha="center", fontsize=8, color=DIM)

    path = os.path.join(OUT_DIR, "pullback_open_equity_curve.png")
    fig.savefig(path, dpi=150, facecolor=BG, bbox_inches="tight")
    print(f"Saved: {path}")
    plt.close(fig)


if __name__ == "__main__":
    sysB = load_system_b()
    draw_stats_slide(sysB)
    draw_equity_curve(sysB)
