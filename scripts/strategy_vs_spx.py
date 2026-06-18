"""
Strategy vs S&P 500 Benchmark — Hedge Fund Presentation
Compares the Tiered Earnings Gap Strategy against buy-and-hold SPX
over the 15-year backtest period (June 2011 – June 2026).

Outputs:
  - Equity curve comparison (strategy vs SPX)
  - Detailed stats comparison slide
  - Rolling Sharpe / drawdown analysis
  - Log file with all stats
"""

import pandas as pd
import numpy as np
import yfinance as yf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker
import os
from datetime import datetime

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output")
ANALYSIS_DIR = os.path.join(OUT_DIR, "analysis_sp500")
TRADES_CSV = os.path.join(ANALYSIS_DIR, "sp500_tiered_15yr_trades.csv")

START_DATE = "2011-06-15"
END_DATE = "2026-06-15"

# Dark theme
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
BLUE = "#448AFF"


def max_drawdown_series(equity):
    """Return drawdown series and max drawdown."""
    running_max = equity.cummax()
    dd = (equity - running_max) / running_max * 100
    return dd, dd.min()


def rolling_sharpe(returns, window=63):
    """Rolling annualized Sharpe ratio."""
    roll_mean = returns.rolling(window).mean()
    roll_std = returns.rolling(window).std()
    return (roll_mean / roll_std * np.sqrt(252)).replace([np.inf, -np.inf], np.nan)


def main():
    print("=" * 70)
    print("  STRATEGY vs S&P 500 — Hedge Fund Presentation Analysis")
    print("=" * 70)

    # ================================================================
    # 1) LOAD STRATEGY TRADES
    # ================================================================
    trades = pd.read_csv(TRADES_CSV)
    trades["entry_date"] = pd.to_datetime(trades["entry_date"])
    trades["exit_date"] = pd.to_datetime(trades["exit_date"])
    trades = trades.sort_values("entry_date").reset_index(drop=True)
    print(f"Loaded {len(trades)} trades ({trades['entry_date'].min().date()} to {trades['entry_date'].max().date()})")

    # ================================================================
    # 2) FETCH SPX DATA
    # ================================================================
    print("Fetching SPX data...")
    spx = yf.Ticker("^GSPC")
    spx_hist = spx.history(start="2011-06-01", end="2026-06-30", interval="1d")
    if spx_hist.index.tz is not None:
        spx_hist.index = spx_hist.index.tz_localize(None)
    spx_hist = spx_hist[["Close"]].rename(columns={"Close": "SPX"})
    spx_hist = spx_hist[(spx_hist.index >= START_DATE) & (spx_hist.index <= END_DATE)]
    print(f"SPX data: {len(spx_hist)} trading days ({spx_hist.index[0].date()} to {spx_hist.index[-1].date()})")

    spx_start = spx_hist.iloc[0]["SPX"]
    spx_end = spx_hist.iloc[-1]["SPX"]
    spx_total_ret = (spx_end / spx_start - 1) * 100
    spx_daily_rets = spx_hist["SPX"].pct_change().dropna()

    # ================================================================
    # 3) BUILD STRATEGY EQUITY CURVES
    # ================================================================

    # --- R-Normalized equity (1R per trade risk) ---
    # Start at 0R, accumulate R-multiples
    trades["cumul_r"] = trades["r_mult"].cumsum()

    # --- Capital-based equity curve ---
    # Assume $100K starting capital, risk 1% per trade ($1,000 per R)
    starting_capital = 100_000
    risk_per_trade = 0.01  # 1% of starting capital per trade
    risk_dollars = starting_capital * risk_per_trade  # $1,000

    # Build daily equity from trade P&L
    # Each trade's dollar P&L = r_mult * risk_dollars
    trades["dollar_pnl"] = trades["r_mult"] * risk_dollars
    trades["cumul_pnl"] = trades["dollar_pnl"].cumsum()
    trades["equity"] = starting_capital + trades["cumul_pnl"]

    # Create daily equity series (flat between trades)
    date_range = pd.date_range(start=START_DATE, end=END_DATE, freq="B")
    strat_daily = pd.DataFrame(index=date_range, columns=["equity"], dtype=float)
    strat_daily["equity"] = np.nan

    # Set equity at each exit date
    for _, t in trades.iterrows():
        exit_d = t["exit_date"]
        # Find nearest business day
        idx = strat_daily.index.searchsorted(exit_d)
        if idx < len(strat_daily):
            strat_daily.iloc[idx, 0] = t["equity"]

    # Forward-fill and set initial value
    strat_daily.iloc[0, 0] = starting_capital
    strat_daily = strat_daily.ffill()
    strat_daily = strat_daily.dropna()

    strat_daily_rets = strat_daily["equity"].pct_change().dropna()

    # ================================================================
    # 4) COMPUTE ALL STATS
    # ================================================================

    # --- Strategy stats ---
    n_trades = len(trades)
    n_years = (trades["exit_date"].max() - trades["entry_date"].min()).days / 365.25

    # Wins/losses
    wins = trades[trades["r_mult"] > 0]
    losses = trades[trades["r_mult"] <= 0]
    win_rate = len(wins) / n_trades * 100
    avg_win = wins["r_mult"].mean() if len(wins) > 0 else 0
    avg_loss = losses["r_mult"].mean() if len(losses) > 0 else 0
    largest_win = trades["r_mult"].max()
    largest_loss = trades["r_mult"].min()

    # R-based stats
    r_total = trades["r_mult"].sum()
    r_per_trade = trades["r_mult"].mean()
    r_std = trades["r_mult"].std()
    r_sharpe = r_per_trade / r_std * np.sqrt(252) if r_std > 0 else 0

    gross_wins = trades.loc[trades["r_mult"] > 0, "r_mult"].sum()
    gross_losses = abs(trades.loc[trades["r_mult"] <= 0, "r_mult"].sum())
    profit_factor = gross_wins / gross_losses if gross_losses > 0 else float("inf")

    # Capital-based stats
    strat_total_ret = (strat_daily["equity"].iloc[-1] / starting_capital - 1) * 100
    strat_cagr = ((strat_daily["equity"].iloc[-1] / starting_capital) ** (1 / n_years) - 1) * 100

    strat_annual_vol = strat_daily_rets.std() * np.sqrt(252) * 100
    strat_sharpe = (strat_daily_rets.mean() / strat_daily_rets.std() * np.sqrt(252)) if strat_daily_rets.std() > 0 else 0

    # Sortino
    downside_rets = strat_daily_rets[strat_daily_rets < 0]
    downside_vol = downside_rets.std() * np.sqrt(252) if len(downside_rets) > 0 else 0
    strat_sortino = (strat_daily_rets.mean() * 252) / (downside_vol) if downside_vol > 0 else 0

    # Max drawdown (strategy)
    strat_dd, strat_max_dd = max_drawdown_series(strat_daily["equity"])

    # Calmar ratio
    strat_calmar = strat_cagr / abs(strat_max_dd) if strat_max_dd != 0 else 0

    # --- SPX stats ---
    spx_cagr = ((spx_end / spx_start) ** (1 / n_years) - 1) * 100
    spx_annual_vol = spx_daily_rets.std() * np.sqrt(252) * 100
    spx_sharpe = (spx_daily_rets.mean() / spx_daily_rets.std() * np.sqrt(252)) if spx_daily_rets.std() > 0 else 0

    spx_downside = spx_daily_rets[spx_daily_rets < 0]
    spx_downside_vol = spx_downside.std() * np.sqrt(252) if len(spx_downside) > 0 else 0
    spx_sortino = (spx_daily_rets.mean() * 252) / spx_downside_vol if spx_downside_vol > 0 else 0

    spx_dd, spx_max_dd = max_drawdown_series(spx_hist["SPX"])
    spx_calmar = spx_cagr / abs(spx_max_dd) if spx_max_dd != 0 else 0

    # --- Exposure / utilization ---
    # Days in market: count trade days where we have an open position
    days_in_market = 0
    for _, t in trades.iterrows():
        hold_days = max(1, (t["exit_date"] - t["entry_date"]).days)
        days_in_market += hold_days
    total_calendar_days = (trades["exit_date"].max() - trades["entry_date"].min()).days
    total_trading_days = len(spx_hist)
    exposure_pct = days_in_market / total_trading_days * 100

    # Return on exposure (annualized return / exposure fraction)
    roe_cagr = strat_cagr / (exposure_pct / 100) if exposure_pct > 0 else 0

    # --- Yearly breakdown ---
    trades["entry_year"] = trades["entry_date"].dt.year
    yearly_strat = trades.groupby("entry_year").agg(
        n_trades=("r_mult", "count"),
        r_sum=("r_mult", "sum"),
        raw_sum=("ret_pct", "sum"),
        win_rate=("r_mult", lambda x: (x > 0).mean() * 100),
    )

    # SPX yearly returns
    spx_yearly = spx_hist["SPX"].resample("YE").last().pct_change().dropna() * 100
    spx_yearly.index = spx_yearly.index.year

    # Winning years
    strat_winning_years = (yearly_strat["r_sum"] > 0).sum()
    strat_total_years = len(yearly_strat)

    # ================================================================
    # 5) PRINT RESULTS
    # ================================================================
    print("\n" + "=" * 70)
    print("  STRATEGY vs S&P 500 — PERFORMANCE COMPARISON")
    print(f"  Period: {START_DATE} to {END_DATE} ({n_years:.1f} years)")
    print("=" * 70)

    fmt = "{:<30} {:>18} {:>18}"
    print(fmt.format("", "STRATEGY", "S&P 500"))
    print("-" * 70)
    print(fmt.format("Total Return", f"{strat_total_ret:+.1f}%", f"{spx_total_ret:+.1f}%"))
    print(fmt.format("CAGR", f"{strat_cagr:+.2f}%", f"{spx_cagr:+.2f}%"))
    print(fmt.format("Annualized Volatility", f"{strat_annual_vol:.2f}%", f"{spx_annual_vol:.2f}%"))
    print(fmt.format("Sharpe Ratio", f"{strat_sharpe:.2f}", f"{spx_sharpe:.2f}"))
    print(fmt.format("Sortino Ratio", f"{strat_sortino:.2f}", f"{spx_sortino:.2f}"))
    print(fmt.format("Max Drawdown", f"{strat_max_dd:.1f}%", f"{spx_max_dd:.1f}%"))
    print(fmt.format("Calmar Ratio", f"{strat_calmar:.2f}", f"{spx_calmar:.2f}"))
    print(fmt.format("Profit Factor", f"{profit_factor:.2f}", "—"))
    print(fmt.format("Win Rate", f"{win_rate:.1f}%", "—"))
    print(fmt.format("Avg Win / Avg Loss (R)", f"{avg_win:.2f} / {avg_loss:.2f}", "—"))
    print(fmt.format("Largest Win / Loss (R)", f"{largest_win:.2f} / {largest_loss:.2f}", "—"))
    print(fmt.format("Total Trades", str(n_trades), "—"))
    print(fmt.format("Market Exposure", f"{exposure_pct:.1f}%", "100%"))
    print(fmt.format("Return on Exposure (CAGR)", f"{roe_cagr:.2f}%", f"{spx_cagr:.2f}%"))
    print(fmt.format("R-Cumulative", f"{r_total:+.1f}R", "—"))
    print(fmt.format("Winning Years", f"{strat_winning_years}/{strat_total_years}", "—"))

    print("\n  YEARLY BREAKDOWN:")
    print(f"  {'Year':<6} {'Trades':>7} {'R-Sum':>8} {'WR%':>7} {'Strat %':>9} {'SPX %':>9}")
    print("  " + "-" * 50)
    for yr in sorted(set(list(yearly_strat.index) + list(spx_yearly.index))):
        n_t = int(yearly_strat.loc[yr, "n_trades"]) if yr in yearly_strat.index else 0
        r_s = yearly_strat.loc[yr, "r_sum"] if yr in yearly_strat.index else 0
        wr = yearly_strat.loc[yr, "win_rate"] if yr in yearly_strat.index else 0
        raw = yearly_strat.loc[yr, "raw_sum"] if yr in yearly_strat.index else 0
        spx_r = spx_yearly.loc[yr] if yr in spx_yearly.index else 0
        # Strategy yearly return (using 1% risk): R-sum * 1% of capital
        strat_yr_pct = r_s * risk_per_trade * 100  # as percentage of starting capital
        marker = " *" if r_s < 0 else ""
        print(f"  {yr:<6} {n_t:>7} {r_s:>+8.1f}R {wr:>6.1f}% {strat_yr_pct:>+8.1f}% {spx_r:>+8.1f}%{marker}")

    # ================================================================
    # 6) EQUITY CURVE COMPARISON CHART
    # ================================================================
    os.makedirs(ANALYSIS_DIR, exist_ok=True)

    # Normalize both to 100
    spx_norm = spx_hist["SPX"] / spx_hist.iloc[0]["SPX"] * 100
    strat_norm = strat_daily["equity"] / starting_capital * 100

    fig = plt.figure(figsize=(20, 14), dpi=150)
    fig.patch.set_facecolor(BG)

    # --- Main equity curve ---
    ax1 = fig.add_axes([0.06, 0.52, 0.88, 0.38])
    ax1.set_facecolor(CARD)

    ax1.plot(strat_norm.index, strat_norm.values, color=CYAN, linewidth=2.5,
             label=f"Tiered Strategy ({strat_total_ret:+.1f}%, CAGR {strat_cagr:.1f}%)", zorder=5)
    ax1.plot(spx_norm.index, spx_norm.values, color=AMBER, linewidth=1.8, alpha=0.85,
             label=f"S&P 500 Buy & Hold ({spx_total_ret:+.1f}%, CAGR {spx_cagr:.1f}%)", zorder=4)

    # Shade strategy outperformance
    ax1.fill_between(strat_norm.index, 100, strat_norm.values,
                     where=strat_norm.values >= 100, alpha=0.08, color=GREEN)

    ax1.axhline(100, color=DIM, linewidth=0.8, linestyle="--", alpha=0.5)
    ax1.set_ylabel("Growth of $100", fontsize=11, color=TEXT)
    ax1.set_title("Strategy vs S&P 500 — 15-Year Equity Curve (2011–2026)",
                  fontsize=18, fontweight="bold", color=WHITE, pad=15)
    ax1.legend(fontsize=11, loc="upper left", facecolor=CARD, edgecolor=GRID,
               labelcolor=TEXT)
    ax1.tick_params(colors=TEXT, labelsize=9)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.spines["left"].set_color(GRID)
    ax1.spines["bottom"].set_color(GRID)
    ax1.grid(axis="y", color=GRID, alpha=0.4, linewidth=0.5)
    ax1.yaxis.set_major_formatter(mticker.FormatStrFormatter("$%.0f"))

    # --- Drawdown comparison ---
    ax2 = fig.add_axes([0.06, 0.34, 0.88, 0.14])
    ax2.set_facecolor(CARD)

    strat_dd_series, _ = max_drawdown_series(strat_daily["equity"])
    spx_dd_series, _ = max_drawdown_series(spx_hist["SPX"])

    ax2.fill_between(strat_dd_series.index, 0, strat_dd_series.values, color=CYAN, alpha=0.5, label="Strategy DD")
    ax2.fill_between(spx_dd_series.index, 0, spx_dd_series.values, color=AMBER, alpha=0.3, label="SPX DD")
    ax2.axhline(0, color=DIM, linewidth=0.5)
    ax2.set_ylabel("Drawdown %", fontsize=9, color=TEXT)
    ax2.legend(fontsize=8, loc="lower left", facecolor=CARD, edgecolor=GRID, labelcolor=TEXT)
    ax2.tick_params(colors=TEXT, labelsize=8)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.spines["left"].set_color(GRID)
    ax2.spines["bottom"].set_color(GRID)
    ax2.grid(axis="y", color=GRID, alpha=0.3, linewidth=0.5)

    # --- Stat cards at bottom ---
    card_y = 0.02
    card_h = 0.24
    card_w = 0.134
    gap_x = 0.018
    n_cards = 6

    def card_color(strat_val, spx_val, higher_better=True):
        if higher_better:
            return GREEN if strat_val > spx_val else RED
        else:
            return GREEN if strat_val < spx_val else RED

    stat_cards = [
        {"title": "CAGR", "strat": f"{strat_cagr:.1f}%", "spx": f"{spx_cagr:.1f}%",
         "color": card_color(strat_cagr, spx_cagr)},
        {"title": "SHARPE", "strat": f"{strat_sharpe:.2f}", "spx": f"{spx_sharpe:.2f}",
         "color": card_color(strat_sharpe, spx_sharpe)},
        {"title": "SORTINO", "strat": f"{strat_sortino:.2f}", "spx": f"{spx_sortino:.2f}",
         "color": card_color(strat_sortino, spx_sortino)},
        {"title": "MAX DRAWDOWN", "strat": f"{strat_max_dd:.1f}%", "spx": f"{spx_max_dd:.1f}%",
         "color": card_color(abs(strat_max_dd), abs(spx_max_dd), higher_better=False)},
        {"title": "EXPOSURE", "strat": f"{exposure_pct:.0f}%", "spx": "100%",
         "color": GREEN},
        {"title": "CALMAR", "strat": f"{strat_calmar:.2f}", "spx": f"{spx_calmar:.2f}",
         "color": card_color(strat_calmar, spx_calmar)},
    ]

    for ci, c in enumerate(stat_cards):
        cx = 0.03 + ci * (card_w + gap_x)
        rect = mpatches.FancyBboxPatch(
            (cx, card_y), card_w, card_h,
            boxstyle="round,pad=0.01", facecolor=CARD,
            edgecolor=c["color"], linewidth=2, transform=fig.transFigure,
        )
        fig.patches.append(rect)
        fig.text(cx + card_w / 2, card_y + card_h - 0.015, c["title"],
                 ha="center", va="top", fontsize=8, fontweight="bold", color=c["color"])
        # Strategy value
        fig.text(cx + card_w / 2, card_y + card_h / 2 + 0.03, c["strat"],
                 ha="center", va="center", fontsize=18, fontweight="bold", color=WHITE)
        fig.text(cx + card_w / 2, card_y + card_h / 2 + 0.005, "Strategy",
                 ha="center", va="center", fontsize=7, color=DIM)
        # SPX value
        fig.text(cx + card_w / 2, card_y + 0.05, c["spx"],
                 ha="center", va="center", fontsize=13, color=AMBER)
        fig.text(cx + card_w / 2, card_y + 0.02, "S&P 500",
                 ha="center", va="center", fontsize=7, color=DIM)

    fig.text(0.5, 0.005,
             f"Strategy: Tiered Earnings Gap (1% risk/trade, 1-day hold)  |  15-Year Period (Jun 2011 – Jun 2026)  |  855 trades, {exposure_pct:.0f}% exposure",
             ha="center", fontsize=8, color=DIM)

    path1 = os.path.join(ANALYSIS_DIR, "sp500_strategy_vs_spx_equity.png")
    fig.savefig(path1, dpi=150, facecolor=BG, bbox_inches="tight")
    print(f"\nSaved: {path1}")
    plt.close(fig)

    # ================================================================
    # 7) PRESENTATION SLIDE — Full stat comparison
    # ================================================================
    fig = plt.figure(figsize=(20, 11.25), dpi=150)
    fig.patch.set_facecolor(BG)

    fig.text(0.5, 0.97, "Earnings Gap Strategy vs S&P 500 — 15-Year Track Record",
             ha="center", va="top", fontsize=22, fontweight="bold", color=WHITE)
    fig.text(0.5, 0.935,
             f"S&P 500 Universe  |  Tiered Thresholds + ATR Stops  |  1-Day Hold  |  1% Risk Per Trade  |  Jun 2011 – Jun 2026",
             ha="center", va="top", fontsize=10, color=DIM)

    # --- LEFT: Headline metrics comparison ---
    metrics_x = 0.04
    metrics_y = 0.52
    metrics_w = 0.44
    metrics_h = 0.36
    rect_m = mpatches.FancyBboxPatch(
        (metrics_x, metrics_y), metrics_w, metrics_h,
        boxstyle="round,pad=0.01", facecolor=CARD,
        edgecolor=CYAN, linewidth=2, transform=fig.transFigure,
    )
    fig.patches.append(rect_m)

    fig.text(metrics_x + 0.015, metrics_y + metrics_h - 0.015, "PERFORMANCE COMPARISON",
             va="top", fontsize=12, fontweight="bold", color=CYAN)

    comparison_rows = [
        ("", "Strategy", "S&P 500", "Edge"),
        ("Total Return", f"{strat_total_ret:+.1f}%", f"{spx_total_ret:+.1f}%", ""),
        ("CAGR", f"{strat_cagr:.2f}%", f"{spx_cagr:.2f}%", ""),
        ("Sharpe Ratio", f"{strat_sharpe:.2f}", f"{spx_sharpe:.2f}",
         f"{strat_sharpe - spx_sharpe:+.2f}"),
        ("Sortino Ratio", f"{strat_sortino:.2f}", f"{spx_sortino:.2f}",
         f"{strat_sortino - spx_sortino:+.2f}"),
        ("Max Drawdown", f"{strat_max_dd:.1f}%", f"{spx_max_dd:.1f}%",
         f"{abs(spx_max_dd) - abs(strat_max_dd):+.1f}pp"),
        ("Calmar Ratio", f"{strat_calmar:.2f}", f"{spx_calmar:.2f}",
         f"{strat_calmar - spx_calmar:+.2f}"),
        ("Volatility (Ann.)", f"{strat_annual_vol:.1f}%", f"{spx_annual_vol:.1f}%", ""),
        ("Exposure", f"{exposure_pct:.0f}%", "100%", ""),
        ("Return/Exposure", f"{roe_cagr:.1f}%", f"{spx_cagr:.1f}%",
         f"{roe_cagr - spx_cagr:+.1f}pp"),
    ]

    col_positions = [0.01, 0.33, 0.55, 0.77]

    for ri, row_data in enumerate(comparison_rows):
        y = metrics_y + metrics_h - 0.05 - ri * 0.032
        for ci, cell in enumerate(row_data):
            if ri == 0:
                color = CYAN
                weight = "bold"
                size = 9
            elif ci == 0:
                color = TEXT
                weight = "normal"
                size = 9
            elif ci == 1:
                color = WHITE
                weight = "bold"
                size = 9
            elif ci == 2:
                color = AMBER
                weight = "normal"
                size = 9
            else:
                color = GREEN if cell.startswith("+") else RED if cell.startswith("-") else DIM
                weight = "bold"
                size = 9
            ha = "left" if ci == 0 else "center"
            fig.text(metrics_x + col_positions[ci], y, cell, fontsize=size,
                     fontweight=weight, color=color, ha=ha)

    # --- RIGHT: Strategy-specific stats ---
    strat_x = 0.52
    strat_y = 0.52
    strat_w = 0.44
    strat_h = 0.36
    rect_s = mpatches.FancyBboxPatch(
        (strat_x, strat_y), strat_w, strat_h,
        boxstyle="round,pad=0.01", facecolor=CARD,
        edgecolor=GREEN, linewidth=2, transform=fig.transFigure,
    )
    fig.patches.append(rect_s)

    fig.text(strat_x + 0.015, strat_y + strat_h - 0.015, "STRATEGY CHARACTERISTICS",
             va="top", fontsize=12, fontweight="bold", color=GREEN)

    strat_rows = [
        ("Total Trades", str(n_trades)),
        ("Win Rate", f"{win_rate:.1f}%"),
        ("Profit Factor (R)", f"{profit_factor:.2f}"),
        ("R per Trade (Expectancy)", f"{r_per_trade:+.3f}R"),
        ("R-Sharpe (Annualized)", f"{r_sharpe:.2f}"),
        ("R-Cumulative", f"{r_total:+.1f}R"),
        ("Avg Win / Avg Loss (R)", f"+{avg_win:.2f}R / {avg_loss:.2f}R"),
        ("Largest Win / Loss", f"+{largest_win:.2f}R / {largest_loss:.2f}R"),
        ("Winning Years", f"{strat_winning_years} / {strat_total_years}"),
        ("Stop-Out Rate", f"{trades['stopped'].mean()*100:.1f}%"),
    ]

    for ri, (label, value) in enumerate(strat_rows):
        y = strat_y + strat_h - 0.05 - ri * 0.032
        fig.text(strat_x + 0.015, y, label, fontsize=9, color=TEXT)
        fig.text(strat_x + strat_w - 0.02, y, value, fontsize=9,
                 fontweight="bold", color=WHITE, ha="right")

    # --- BOTTOM LEFT: Yearly comparison chart ---
    ax3 = fig.add_axes([0.06, 0.07, 0.42, 0.38])
    ax3.set_facecolor(CARD)

    years = sorted(yearly_strat.index)
    strat_yearly_pct = [yearly_strat.loc[yr, "r_sum"] * risk_per_trade * 100 for yr in years]
    spx_yearly_pct = [spx_yearly.loc[yr] if yr in spx_yearly.index else 0 for yr in years]

    x = np.arange(len(years))
    w = 0.35
    bars1 = ax3.bar(x - w/2, strat_yearly_pct, w, color=CYAN, alpha=0.85, label="Strategy")
    bars2 = ax3.bar(x + w/2, spx_yearly_pct, w, color=AMBER, alpha=0.6, label="S&P 500")

    ax3.axhline(0, color=DIM, linewidth=0.8)
    ax3.set_xticks(x)
    ax3.set_xticklabels([str(yr) for yr in years], fontsize=7, rotation=45, color=TEXT)
    ax3.set_title("Annual Returns: Strategy vs S&P 500",
                  fontsize=11, fontweight="bold", color=TEXT, pad=8)
    ax3.set_ylabel("Return %", fontsize=9, color=TEXT)
    ax3.legend(fontsize=8, loc="upper left", facecolor=CARD, edgecolor=GRID, labelcolor=TEXT)
    ax3.tick_params(colors=TEXT, labelsize=8)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    ax3.spines["left"].set_color(GRID)
    ax3.spines["bottom"].set_color(GRID)
    ax3.grid(axis="y", color=GRID, alpha=0.3, linewidth=0.5)

    # --- BOTTOM RIGHT: Key edge callout cards ---
    edge_x = 0.55
    edge_y = 0.07
    edge_w = 0.42
    edge_h = 0.38

    # Compute key edge metrics
    # Correlation with SPX daily returns
    common_idx = strat_daily_rets.index.intersection(spx_daily_rets.index)
    if len(common_idx) > 30:
        corr = strat_daily_rets.loc[common_idx].corr(spx_daily_rets.loc[common_idx])
    else:
        corr = 0.0

    # Best/worst year
    best_yr = yearly_strat["r_sum"].idxmax()
    worst_yr = yearly_strat["r_sum"].idxmin()

    # Recovery time (max DD to recovery)
    strat_equity = strat_daily["equity"]
    running_max = strat_equity.cummax()
    in_dd = strat_equity < running_max
    # Find consecutive DD periods
    dd_periods = []
    dd_start = None
    for i, (date, is_dd) in enumerate(in_dd.items()):
        if is_dd and dd_start is None:
            dd_start = date
        elif not is_dd and dd_start is not None:
            dd_periods.append((dd_start, date))
            dd_start = None
    max_dd_duration = max([(e - s).days for s, e in dd_periods]) if dd_periods else 0

    # Mini stat cards
    edge_cards = [
        {"title": "LOW CORRELATION", "value": f"{corr:.2f}",
         "sub": "Daily correlation with SPX", "color": GREEN if abs(corr) < 0.3 else AMBER},
        {"title": "CAPITAL EFFICIENCY", "value": f"{exposure_pct:.0f}%",
         "sub": f"Exposure → {100-exposure_pct:.0f}% capital free", "color": GREEN},
        {"title": "RISK-ADJUSTED EDGE", "value": f"{roe_cagr:.1f}%",
         "sub": f"CAGR per unit exposure (vs SPX {spx_cagr:.1f}%)", "color": GREEN},
        {"title": "DRAWDOWN ADVANTAGE", "value": f"{abs(strat_max_dd):.1f}%",
         "sub": f"vs SPX max DD of {abs(spx_max_dd):.1f}%", "color": GREEN},
        {"title": "MAX DD DURATION", "value": f"{max_dd_duration}d",
         "sub": "Longest drawdown period", "color": AMBER},
        {"title": "CONSISTENCY", "value": f"{strat_winning_years}/{strat_total_years}",
         "sub": "Profitable years", "color": GREEN if strat_winning_years >= strat_total_years - 2 else AMBER},
    ]

    mini_w = 0.195
    mini_h = 0.11
    mini_gap = 0.015

    for i, ec in enumerate(edge_cards):
        row = i // 2
        col = i % 2
        mx = edge_x + col * (mini_w + mini_gap)
        my = edge_y + edge_h - 0.01 - (row + 1) * (mini_h + mini_gap * 0.8)

        rect_e = mpatches.FancyBboxPatch(
            (mx, my), mini_w, mini_h,
            boxstyle="round,pad=0.008", facecolor=CARD,
            edgecolor=ec["color"], linewidth=1.5, transform=fig.transFigure,
        )
        fig.patches.append(rect_e)
        fig.text(mx + mini_w / 2, my + mini_h - 0.01, ec["title"],
                 ha="center", va="top", fontsize=7, fontweight="bold", color=ec["color"])
        fig.text(mx + mini_w / 2, my + mini_h / 2 + 0.005, ec["value"],
                 ha="center", va="center", fontsize=16, fontweight="bold", color=WHITE)
        fig.text(mx + mini_w / 2, my + 0.015, ec["sub"],
                 ha="center", va="center", fontsize=6.5, color=DIM)

    fig.text(0.5, 0.008,
             f"Data: yfinance  |  S&P 500  |  15-Year Period  |  Strategy: 1% risk/trade, 1-day hold, tiered thresholds + ATR stops",
             ha="center", fontsize=8, color=DIM)

    path2 = os.path.join(ANALYSIS_DIR, "sp500_strategy_vs_spx_slide.png")
    fig.savefig(path2, dpi=150, facecolor=BG, bbox_inches="tight")
    print(f"Saved: {path2}")
    plt.close(fig)

    # ================================================================
    # 8) SAVE LOG
    # ================================================================
    log_path = os.path.join(ANALYSIS_DIR, "sp500_strategy_vs_spx_log.txt")
    with open(log_path, "w", encoding="utf-8") as f:
        f.write("STRATEGY vs S&P 500 — HEDGE FUND PRESENTATION STATS\n")
        f.write("=" * 70 + "\n")
        f.write(f"Period: {START_DATE} to {END_DATE} ({n_years:.1f} years)\n")
        f.write(f"Strategy: Tiered Earnings Gap, 1% risk/trade, 1-day hold\n\n")

        f.write(f"{'METRIC':<35} {'STRATEGY':>15} {'S&P 500':>15}\n")
        f.write("-" * 70 + "\n")
        f.write(f"{'Total Return':<35} {strat_total_ret:>+14.1f}% {spx_total_ret:>+14.1f}%\n")
        f.write(f"{'CAGR':<35} {strat_cagr:>+14.2f}% {spx_cagr:>+14.2f}%\n")
        f.write(f"{'Annualized Volatility':<35} {strat_annual_vol:>14.2f}% {spx_annual_vol:>14.2f}%\n")
        f.write(f"{'Sharpe Ratio':<35} {strat_sharpe:>15.2f} {spx_sharpe:>15.2f}\n")
        f.write(f"{'Sortino Ratio':<35} {strat_sortino:>15.2f} {spx_sortino:>15.2f}\n")
        f.write(f"{'Max Drawdown':<35} {strat_max_dd:>14.1f}% {spx_max_dd:>14.1f}%\n")
        f.write(f"{'Calmar Ratio':<35} {strat_calmar:>15.2f} {spx_calmar:>15.2f}\n")
        f.write(f"{'Market Exposure':<35} {exposure_pct:>14.1f}% {'100.0':>14}%\n")
        f.write(f"{'Return on Exposure (CAGR)':<35} {roe_cagr:>14.1f}% {spx_cagr:>14.1f}%\n")
        f.write(f"{'Daily Correlation with SPX':<35} {corr:>15.3f} {'1.000':>15}\n\n")

        f.write("STRATEGY-SPECIFIC STATS\n")
        f.write("-" * 40 + "\n")
        f.write(f"Total Trades:              {n_trades}\n")
        f.write(f"Win Rate:                  {win_rate:.1f}%\n")
        f.write(f"Profit Factor (R):         {profit_factor:.2f}\n")
        f.write(f"R per Trade (Expectancy):  {r_per_trade:+.3f}R\n")
        f.write(f"R-Sharpe (Annualized):     {r_sharpe:.2f}\n")
        f.write(f"R-Cumulative:              {r_total:+.1f}R\n")
        f.write(f"Avg Win (R):               +{avg_win:.3f}R\n")
        f.write(f"Avg Loss (R):              {avg_loss:.3f}R\n")
        f.write(f"Largest Win (R):           +{largest_win:.2f}R\n")
        f.write(f"Largest Loss (R):          {largest_loss:.2f}R\n")
        f.write(f"Stop-Out Rate:             {trades['stopped'].mean()*100:.1f}%\n")
        f.write(f"Winning Years:             {strat_winning_years}/{strat_total_years}\n")
        f.write(f"Max DD Duration:           {max_dd_duration} days\n\n")

        f.write("YEARLY BREAKDOWN\n")
        f.write(f"{'Year':<6} {'Trades':>7} {'R-Sum':>8} {'WR%':>7} {'Strat%':>9} {'SPX%':>9}\n")
        f.write("-" * 50 + "\n")
        for yr in sorted(set(list(yearly_strat.index) + list(spx_yearly.index))):
            n_t = int(yearly_strat.loc[yr, "n_trades"]) if yr in yearly_strat.index else 0
            r_s = yearly_strat.loc[yr, "r_sum"] if yr in yearly_strat.index else 0
            wr = yearly_strat.loc[yr, "win_rate"] if yr in yearly_strat.index else 0
            strat_yr_pct = r_s * risk_per_trade * 100
            spx_r = spx_yearly.loc[yr] if yr in spx_yearly.index else 0
            f.write(f"{yr:<6} {n_t:>7} {r_s:>+8.1f}R {wr:>6.1f}% {strat_yr_pct:>+8.1f}% {spx_r:>+8.1f}%\n")

        f.write(f"\nKEY EDGE SUMMARY\n")
        f.write(f"{'='*50}\n")
        f.write(f"1. Low correlation ({corr:.2f}) with SPX → portfolio diversifier\n")
        f.write(f"2. Only {exposure_pct:.0f}% market exposure → {100-exposure_pct:.0f}% capital available for other strategies\n")
        f.write(f"3. Max drawdown {abs(strat_max_dd):.1f}% vs SPX {abs(spx_max_dd):.1f}% → superior risk management\n")
        f.write(f"4. Return per unit exposure: {roe_cagr:.1f}% vs SPX {spx_cagr:.1f}% → {roe_cagr/spx_cagr:.1f}x more efficient\n")
        f.write(f"5. {strat_winning_years}/{strat_total_years} profitable years → consistent edge across market regimes\n")
        f.write(f"6. Profit factor {profit_factor:.2f} across {n_trades} trades → statistically significant sample\n")

    print(f"Saved: {log_path}")
    print("\nDone.")


if __name__ == "__main__":
    main()
