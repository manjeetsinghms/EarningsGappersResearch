"""
Russell 3000 - Long & Short Breakout Portfolio with 1% Risk Per Trade
======================================================================
LONG:  Gap >= +5%, positive close Day 0, vol > 2x, D0 close in top 1/3
       Buy Day 1 Open (breakout), Stop at Day 0 Close
SHORT: Gap <= -5%, negative close Day 0, vol > 2x, D0 close in bottom 1/3
       Short Day 1 Open (breakdown), Stop at Day 0 Close

Gap open handling:
  - Long: if D1 opens below D0 close -> stopped at open (gap-down through stop)
  - Short: if D1 opens above D0 close -> stopped at open (gap-up through stop)

1% risk per trade: position size = 1% / abs(entry - stop) distance
"""

import os
import sys
import io
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yfinance as yf

if sys.stdout.encoding != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(PROJECT_DIR, "output", "R3000")
BULL_CSV = os.path.join(OUTPUT_DIR, "r3000_bullish_day1to5.csv")
BEAR_CSV = os.path.join(OUTPUT_DIR, "r3000_bearish_day1to5.csv")


def compute_long_trades():
    """Long: gap>=+5%, C>O, vol>2x, D0 close in top 1/3. Buy D1 open, stop D0 close."""
    df = pd.read_csv(BULL_CSV)
    df = df.dropna(subset=["day1_open", "day1_close", "day1_high", "day1_low"])

    # D0 close position filter: top 1/3
    d0_range = df["day0_high"] - df["day0_low"]
    df["day0_range_pos"] = (df["day0_close"] - df["day0_low"]) / d0_range.replace(0, np.nan)
    df = df[df["day0_range_pos"] > 0.667].copy()

    df["date"] = pd.to_datetime(df["reaction_date"])
    df["entry"] = df["day1_open"]
    df["stop_price"] = df["day0_close"]

    # Gap open handling: if D1 opens below D0 close -> immediate stop at open
    df["gap_below_stop"] = df["day1_open"] < df["day0_close"]
    # Normal stop: D1 low dips to D0 close
    df["stop_hit_intraday"] = (~df["gap_below_stop"]) & (df["day1_low"] <= df["day0_close"])
    df["stopped"] = df["gap_below_stop"] | df["stop_hit_intraday"]

    # Returns
    # Gap below stop: loss = (open - open) = 0 if we enter and immediately stop at same price
    # Actually if D1 opens below stop, we still enter at open but are immediately stopped at open
    # (can't get filled at stop price which is above open). Loss = 0 on that trade.
    # More realistically: skip the trade (no valid breakout)
    # Let's skip trades where D1 opens below stop (no breakout continuation)
    valid = df[~df["gap_below_stop"]].copy()

    # For valid trades: stop hit if D1 low <= D0 close
    valid["stopped"] = valid["day1_low"] <= valid["stop_price"]
    stop_ret = (valid["stop_price"] - valid["entry"]) / valid["entry"] * 100
    hold_ret = (valid["day1_close"] - valid["entry"]) / valid["entry"] * 100
    valid["ret_pct"] = np.where(valid["stopped"], stop_ret, hold_ret)

    # Risk distance for position sizing (% from entry to stop)
    valid["risk_dist_pct"] = (valid["entry"] - valid["stop_price"]) / valid["entry"] * 100
    # Position size = 1% / risk_dist_pct (as multiple of base unit)
    valid["pos_size"] = 1.0 / valid["risk_dist_pct"].replace(0, np.nan)
    valid["pos_size"] = valid["pos_size"].clip(upper=10)  # cap at 10x to avoid insane leverage
    # Portfolio return per trade = ret_pct * pos_size (but capped)
    valid["portfolio_ret"] = valid["ret_pct"] * valid["pos_size"]

    valid["side"] = "LONG"
    return valid[["date", "ticker", "entry", "stop_price", "stopped", "ret_pct",
                  "risk_dist_pct", "pos_size", "portfolio_ret", "side",
                  "day1_close", "day0_close", "gap_pct"]].copy()


def compute_short_trades():
    """Short: gap<=-5%, C<O, vol>2x, D0 close in bottom 1/3. Short D1 open, stop D0 close."""
    df = pd.read_csv(BEAR_CSV)
    df = df.dropna(subset=["day1_open", "day1_close", "day1_high", "day1_low"])

    # D0 close position filter: bottom 1/3
    d0_range = df["day0_high"] - df["day0_low"]
    df["day0_range_pos"] = (df["day0_close"] - df["day0_low"]) / d0_range.replace(0, np.nan)
    df = df[df["day0_range_pos"] < 0.333].copy()

    df["date"] = pd.to_datetime(df["reaction_date"])
    df["entry"] = df["day1_open"]  # short entry
    df["stop_price"] = df["day0_close"]  # stop above (buy to cover if rallies above D0 close)

    # Gap open handling: if D1 opens ABOVE D0 close -> immediate stop (gap through stop)
    df["gap_above_stop"] = df["day1_open"] > df["day0_close"]
    # Skip trades where D1 gaps above stop (no valid breakdown)
    valid = df[~df["gap_above_stop"]].copy()

    # For valid trades: stop hit if D1 high >= D0 close (rallies to stop)
    valid["stopped"] = valid["day1_high"] >= valid["stop_price"]
    # Short returns: (entry - exit) / entry
    stop_ret = (valid["entry"] - valid["stop_price"]) / valid["entry"] * 100  # negative (loss)
    hold_ret = (valid["entry"] - valid["day1_close"]) / valid["entry"] * 100  # positive if drops
    valid["ret_pct"] = np.where(valid["stopped"], stop_ret, hold_ret)

    # Risk distance for shorts: stop is above entry
    valid["risk_dist_pct"] = (valid["stop_price"] - valid["entry"]) / valid["entry"] * 100
    valid["pos_size"] = 1.0 / valid["risk_dist_pct"].replace(0, np.nan)
    valid["pos_size"] = valid["pos_size"].clip(upper=10)
    valid["portfolio_ret"] = valid["ret_pct"] * valid["pos_size"]

    valid["side"] = "SHORT"
    return valid[["date", "ticker", "entry", "stop_price", "stopped", "ret_pct",
                  "risk_dist_pct", "pos_size", "portfolio_ret", "side",
                  "day1_close", "day0_close", "gap_pct"]].copy()


def get_spx_returns(start_date, end_date):
    """Get SPX daily returns for benchmark."""
    spx = yf.Ticker("^GSPC").history(start=start_date, end=end_date, interval="1d")
    if spx.index.tz is not None:
        spx.index = spx.index.tz_localize(None)
    spx["ret"] = spx["Close"].pct_change() * 100
    spx["cumul"] = spx["ret"].cumsum()
    return spx


def print_stats(trades, label):
    """Print strategy stats."""
    n = len(trades)
    if n == 0:
        print(f"  {label}: No trades")
        return

    n_stopped = trades["stopped"].sum()
    winners = trades["ret_pct"] > 0
    wr = winners.mean() * 100
    avg_ret = trades["ret_pct"].mean()
    avg_win = trades[winners]["ret_pct"].mean() if winners.any() else 0
    avg_loss = trades[~winners]["ret_pct"].mean() if (~winners).any() else 0
    pf_w = trades[winners]["ret_pct"].sum() if winners.any() else 0
    pf_l = abs(trades[~winners]["ret_pct"].sum()) if (~winners).any() else 1
    pf = pf_w / pf_l if pf_l > 0 else 999
    cumul = trades["ret_pct"].sum()

    # Portfolio (risk-adjusted) stats
    port_winners = trades["portfolio_ret"] > 0
    port_wr = port_winners.mean() * 100
    port_avg = trades["portfolio_ret"].mean()
    port_cumul = trades["portfolio_ret"].sum()
    port_pf_w = trades[port_winners]["portfolio_ret"].sum() if port_winners.any() else 0
    port_pf_l = abs(trades[~port_winners]["portfolio_ret"].sum()) if (~port_winners).any() else 1
    port_pf = port_pf_w / port_pf_l if port_pf_l > 0 else 999

    print(f"\n{'='*70}")
    print(f"  {label}")
    print(f"{'='*70}")
    print(f"  Trades:            {n:,}")
    print(f"  Skipped (gap):     shown below")
    print(f"  Stopped Out:       {n_stopped:,} ({n_stopped/n*100:.1f}%)")
    print(f"  Not Stopped:       {n - n_stopped:,} ({(n-n_stopped)/n*100:.1f}%)")
    print(f"  --- Raw Returns (equal size) ---")
    print(f"  Win Rate:          {wr:.1f}%")
    print(f"  Avg Return:        {avg_ret:+.2f}%")
    print(f"  Avg Winner:        {avg_win:+.2f}%")
    print(f"  Avg Loser:         {avg_loss:.2f}%")
    print(f"  Profit Factor:     {pf:.2f}")
    print(f"  Cumulative:        {cumul:+.1f}%")
    print(f"  --- 1% Risk Per Trade ---")
    print(f"  Avg Risk Dist:     {trades['risk_dist_pct'].mean():.2f}%")
    print(f"  Avg Pos Size:      {trades['pos_size'].mean():.2f}x")
    print(f"  Port Win Rate:     {port_wr:.1f}%")
    print(f"  Port Avg Ret:      {port_avg:+.2f}%")
    print(f"  Port PF:           {port_pf:.2f}")
    print(f"  Port Cumulative:   {port_cumul:+.1f}%")

    # Not-stopped subset
    ns = trades[~trades["stopped"]]
    if len(ns) > 0:
        ns_wr = (ns["ret_pct"] > 0).mean() * 100
        ns_avg = ns["ret_pct"].mean()
        print(f"  --- When NOT Stopped ---")
        print(f"  N: {len(ns):,} | WR: {ns_wr:.1f}% | Avg: {ns_avg:+.2f}%")


def main():
    print("=" * 70)
    print("  EARNINGS GAP BREAKOUT PORTFOLIO - LONG & SHORT")
    print("  1% Risk Per Trade | Russell 3000 | 10-Year Backtest")
    print("=" * 70)

    # Compute trades
    longs = compute_long_trades()
    shorts = compute_short_trades()

    print(f"\nLong trades (valid, after gap-open filter): {len(longs):,}")
    print(f"Short trades (valid, after gap-open filter): {len(shorts):,}")

    # How many skipped due to gap
    bull_df = pd.read_csv(BULL_CSV)
    bull_df = bull_df.dropna(subset=["day1_open", "day1_close"])
    d0r = bull_df["day0_high"] - bull_df["day0_low"]
    bull_df["rp"] = (bull_df["day0_close"] - bull_df["day0_low"]) / d0r.replace(0, np.nan)
    bull_top = bull_df[bull_df["rp"] > 0.667]
    bull_gap_skip = (bull_top["day1_open"] < bull_top["day0_close"]).sum()
    print(f"  Long: {len(bull_top):,} qualifying, {bull_gap_skip:,} skipped (D1 open < D0 close), {len(longs):,} traded")

    bear_df = pd.read_csv(BEAR_CSV)
    bear_df = bear_df.dropna(subset=["day1_open", "day1_close"])
    d0r2 = bear_df["day0_high"] - bear_df["day0_low"]
    bear_df["rp"] = (bear_df["day0_close"] - bear_df["day0_low"]) / d0r2.replace(0, np.nan)
    bear_bot = bear_df[bear_df["rp"] < 0.333]
    bear_gap_skip = (bear_bot["day1_open"] > bear_bot["day0_close"]).sum()
    print(f"  Short: {len(bear_bot):,} qualifying, {bear_gap_skip:,} skipped (D1 open > D0 close), {len(shorts):,} traded")

    # Print stats
    print_stats(longs, "LONG STRATEGY: Buy D1 Open, Stop D0 Close (Top 1/3)")
    print_stats(shorts, "SHORT STRATEGY: Short D1 Open, Stop D0 Close (Bottom 1/3)")

    # Combined portfolio
    combined = pd.concat([longs, shorts], ignore_index=True)
    combined = combined.sort_values("date").reset_index(drop=True)
    print_stats(combined, "COMBINED PORTFOLIO (Long + Short)")

    # Get SPX for comparison
    start_date = combined["date"].min().strftime("%Y-%m-%d")
    end_date = (combined["date"].max() + pd.Timedelta(days=5)).strftime("%Y-%m-%d")
    print(f"\nFetching SPX data from {start_date} to {end_date}...")
    spx = get_spx_returns(start_date, end_date)
    spx_total = spx["cumul"].iloc[-1] if len(spx) > 0 else 0
    print(f"  SPX cumulative return over period: {spx_total:+.1f}%")

    # Equity curves
    longs_sorted = longs.sort_values("date").reset_index(drop=True)
    shorts_sorted = shorts.sort_values("date").reset_index(drop=True)

    longs_sorted["cumul_port"] = longs_sorted["portfolio_ret"].cumsum()
    shorts_sorted["cumul_port"] = shorts_sorted["portfolio_ret"].cumsum()
    combined["cumul_port"] = combined["portfolio_ret"].cumsum()

    # Also raw cumul
    longs_sorted["cumul_raw"] = longs_sorted["ret_pct"].cumsum()
    shorts_sorted["cumul_raw"] = shorts_sorted["ret_pct"].cumsum()
    combined["cumul_raw"] = combined["ret_pct"].cumsum()

    # --- SLIDE 1: LONG vs SPX ---
    BG = "#181C20"
    CARD = "#23272E"
    GREEN = "#4CAF50"
    RED = "#EF5350"
    GOLD = "#FFD700"
    WHITE = "#FFFFFF"
    GRAY = "#B0B0B0"
    BLUE = "#42A5F5"
    CYAN = "#00E5FF"
    MAGENTA = "#FF4081"

    # Slide 1: Long equity curve
    fig1, ax1 = plt.subplots(1, 1, figsize=(16, 9), facecolor=BG)
    ax1.set_facecolor(CARD)

    ax1.plot(longs_sorted["date"].values, longs_sorted["cumul_port"].values,
             color=CYAN, linewidth=1.5, label=f"Long Strategy ({longs_sorted['cumul_port'].iloc[-1]:+.0f}%)")
    # SPX aligned to same date range
    spx_aligned = spx.loc[spx.index >= longs_sorted["date"].min()]
    if len(spx_aligned) > 0:
        ax1.plot(spx_aligned.index, spx_aligned["cumul"].values,
                 color=GRAY, linewidth=1.2, alpha=0.7, label=f"SPX Buy & Hold ({spx_aligned['cumul'].iloc[-1]:+.0f}%)")

    ax1.axhline(0, color=GRAY, linewidth=0.5, alpha=0.3)
    ax1.set_title("BULLISH GAP BREAKOUT - 1% Risk Per Trade vs SPX", fontsize=16, color=WHITE, fontweight="bold", pad=15)
    ax1.set_xlabel("Date", fontsize=10, color=GRAY)
    ax1.set_ylabel("Cumulative Return (%)", fontsize=10, color=GRAY)
    ax1.legend(fontsize=11, loc="upper left", facecolor=CARD, edgecolor=GRAY, labelcolor=WHITE)
    ax1.tick_params(colors=GRAY, labelsize=8)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.spines["left"].set_color(GRAY)
    ax1.spines["bottom"].set_color(GRAY)
    ax1.grid(axis="y", color=GRAY, alpha=0.2)

    # Stats text
    l_n = len(longs_sorted)
    l_wr = (longs_sorted["ret_pct"] > 0).mean() * 100
    l_pf_w = longs_sorted[longs_sorted["portfolio_ret"] > 0]["portfolio_ret"].sum()
    l_pf_l = abs(longs_sorted[longs_sorted["portfolio_ret"] <= 0]["portfolio_ret"].sum())
    l_pf = l_pf_w / l_pf_l if l_pf_l > 0 else 999
    fig1.text(0.5, 0.02,
              f"Conditions: Gap >= +5% | C > O | Vol > 2x | D0 Close Top 1/3 | "
              f"N={l_n:,} | WR={l_wr:.0f}% | PF={l_pf:.2f} | "
              f"Stopped={longs_sorted['stopped'].mean()*100:.0f}%",
              ha="center", fontsize=9, color=GRAY)

    fig1.tight_layout(rect=[0, 0.04, 1, 0.96])
    path1 = os.path.join(OUTPUT_DIR, "r3000_long_breakout_vs_spx.png")
    fig1.savefig(path1, dpi=150, facecolor=BG, bbox_inches="tight")
    print(f"\nSaved: {path1}")
    plt.close(fig1)

    # Slide 2: Short equity curve
    fig2, ax2 = plt.subplots(1, 1, figsize=(16, 9), facecolor=BG)
    ax2.set_facecolor(CARD)

    ax2.plot(shorts_sorted["date"].values, shorts_sorted["cumul_port"].values,
             color=MAGENTA, linewidth=1.5, label=f"Short Strategy ({shorts_sorted['cumul_port'].iloc[-1]:+.0f}%)")
    spx_aligned_s = spx.loc[spx.index >= shorts_sorted["date"].min()]
    if len(spx_aligned_s) > 0:
        ax2.plot(spx_aligned_s.index, spx_aligned_s["cumul"].values,
                 color=GRAY, linewidth=1.2, alpha=0.7, label=f"SPX Buy & Hold ({spx_aligned_s['cumul'].iloc[-1]:+.0f}%)")

    ax2.axhline(0, color=GRAY, linewidth=0.5, alpha=0.3)
    ax2.set_title("BEARISH GAP BREAKDOWN - 1% Risk Per Trade vs SPX", fontsize=16, color=WHITE, fontweight="bold", pad=15)
    ax2.set_xlabel("Date", fontsize=10, color=GRAY)
    ax2.set_ylabel("Cumulative Return (%)", fontsize=10, color=GRAY)
    ax2.legend(fontsize=11, loc="upper left", facecolor=CARD, edgecolor=GRAY, labelcolor=WHITE)
    ax2.tick_params(colors=GRAY, labelsize=8)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.spines["left"].set_color(GRAY)
    ax2.spines["bottom"].set_color(GRAY)
    ax2.grid(axis="y", color=GRAY, alpha=0.2)

    s_n = len(shorts_sorted)
    s_wr = (shorts_sorted["ret_pct"] > 0).mean() * 100
    s_pf_w = shorts_sorted[shorts_sorted["portfolio_ret"] > 0]["portfolio_ret"].sum()
    s_pf_l = abs(shorts_sorted[shorts_sorted["portfolio_ret"] <= 0]["portfolio_ret"].sum())
    s_pf = s_pf_w / s_pf_l if s_pf_l > 0 else 999
    fig2.text(0.5, 0.02,
              f"Conditions: Gap <= -5% | C < O | Vol > 2x | D0 Close Bottom 1/3 | "
              f"N={s_n:,} | WR={s_wr:.0f}% | PF={s_pf:.2f} | "
              f"Stopped={shorts_sorted['stopped'].mean()*100:.0f}%",
              ha="center", fontsize=9, color=GRAY)

    fig2.tight_layout(rect=[0, 0.04, 1, 0.96])
    path2 = os.path.join(OUTPUT_DIR, "r3000_short_breakdown_vs_spx.png")
    fig2.savefig(path2, dpi=150, facecolor=BG, bbox_inches="tight")
    print(f"Saved: {path2}")
    plt.close(fig2)

    # Slide 3: Combined portfolio
    fig3, ax3 = plt.subplots(1, 1, figsize=(16, 9), facecolor=BG)
    ax3.set_facecolor(CARD)

    ax3.plot(combined["date"].values, combined["cumul_port"].values,
             color=GOLD, linewidth=1.5, label=f"Combined L+S ({combined['cumul_port'].iloc[-1]:+.0f}%)")
    # Overlay individual
    ax3.plot(longs_sorted["date"].values, longs_sorted["cumul_port"].values,
             color=CYAN, linewidth=0.8, alpha=0.5, label=f"Long Only ({longs_sorted['cumul_port'].iloc[-1]:+.0f}%)")
    ax3.plot(shorts_sorted["date"].values, shorts_sorted["cumul_port"].values,
             color=MAGENTA, linewidth=0.8, alpha=0.5, label=f"Short Only ({shorts_sorted['cumul_port'].iloc[-1]:+.0f}%)")
    spx_aligned_c = spx.loc[spx.index >= combined["date"].min()]
    if len(spx_aligned_c) > 0:
        ax3.plot(spx_aligned_c.index, spx_aligned_c["cumul"].values,
                 color=GRAY, linewidth=1.2, alpha=0.7, label=f"SPX ({spx_aligned_c['cumul'].iloc[-1]:+.0f}%)")

    ax3.axhline(0, color=GRAY, linewidth=0.5, alpha=0.3)
    ax3.set_title("COMBINED EARNINGS GAP PORTFOLIO - 1% Risk Per Trade", fontsize=16, color=WHITE, fontweight="bold", pad=15)
    ax3.set_xlabel("Date", fontsize=10, color=GRAY)
    ax3.set_ylabel("Cumulative Return (%)", fontsize=10, color=GRAY)
    ax3.legend(fontsize=10, loc="upper left", facecolor=CARD, edgecolor=GRAY, labelcolor=WHITE)
    ax3.tick_params(colors=GRAY, labelsize=8)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    ax3.spines["left"].set_color(GRAY)
    ax3.spines["bottom"].set_color(GRAY)
    ax3.grid(axis="y", color=GRAY, alpha=0.2)

    c_n = len(combined)
    c_wr = (combined["ret_pct"] > 0).mean() * 100
    c_pf_w = combined[combined["portfolio_ret"] > 0]["portfolio_ret"].sum()
    c_pf_l = abs(combined[combined["portfolio_ret"] <= 0]["portfolio_ret"].sum())
    c_pf = c_pf_w / c_pf_l if c_pf_l > 0 else 999
    fig3.text(0.5, 0.02,
              f"Long + Short Combined | N={c_n:,} | WR={c_wr:.0f}% | PF={c_pf:.2f} | "
              f"Avg Risk Dist={combined['risk_dist_pct'].mean():.1f}%",
              ha="center", fontsize=9, color=GRAY)

    fig3.tight_layout(rect=[0, 0.04, 1, 0.96])
    path3 = os.path.join(OUTPUT_DIR, "r3000_combined_portfolio_vs_spx.png")
    fig3.savefig(path3, dpi=150, facecolor=BG, bbox_inches="tight")
    print(f"Saved: {path3}")
    plt.close(fig3)

    # Slide 4: Trades per day distribution
    fig4, axes = plt.subplots(2, 2, figsize=(16, 10), facecolor=BG)
    fig4.suptitle("TRADE FREQUENCY - What to Expect", fontsize=16, color=WHITE, fontweight="bold", y=0.96)

    # Trades per date (combined)
    trades_per_day = combined.groupby("date").size()
    long_per_day = longs_sorted.groupby("date").size()
    short_per_day = shorts_sorted.groupby("date").size()

    # Top left: histogram of trades per day (combined)
    ax = axes[0, 0]
    ax.set_facecolor(CARD)
    counts = trades_per_day.value_counts().sort_index()
    ax.bar(counts.index, counts.values, color=GOLD, alpha=0.8)
    ax.set_xlabel("Trades per Day", fontsize=9, color=GRAY)
    ax.set_ylabel("# of Days", fontsize=9, color=GRAY)
    ax.set_title(f"Combined: Trades/Day Distribution\nAvg={trades_per_day.mean():.1f}, Max={trades_per_day.max()}", fontsize=10, color=WHITE)
    ax.tick_params(colors=GRAY, labelsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(GRAY)
    ax.spines["bottom"].set_color(GRAY)

    # Top right: trades per day over time
    ax = axes[0, 1]
    ax.set_facecolor(CARD)
    ax.bar(trades_per_day.index, trades_per_day.values, color=GOLD, alpha=0.6, width=2)
    ax.set_xlabel("Date", fontsize=9, color=GRAY)
    ax.set_ylabel("Trades", fontsize=9, color=GRAY)
    ax.set_title("Combined: Trades Per Day Over Time", fontsize=10, color=WHITE)
    ax.tick_params(colors=GRAY, labelsize=7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(GRAY)
    ax.spines["bottom"].set_color(GRAY)

    # Bottom left: long trades per day
    ax = axes[1, 0]
    ax.set_facecolor(CARD)
    l_counts = long_per_day.value_counts().sort_index()
    ax.bar(l_counts.index, l_counts.values, color=CYAN, alpha=0.8)
    ax.set_xlabel("Trades per Day", fontsize=9, color=GRAY)
    ax.set_ylabel("# of Days", fontsize=9, color=GRAY)
    ax.set_title(f"Long: Trades/Day (Avg={long_per_day.mean():.1f}, Max={long_per_day.max()})", fontsize=10, color=WHITE)
    ax.tick_params(colors=GRAY, labelsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(GRAY)
    ax.spines["bottom"].set_color(GRAY)

    # Bottom right: short trades per day
    ax = axes[1, 1]
    ax.set_facecolor(CARD)
    s_counts = short_per_day.value_counts().sort_index()
    ax.bar(s_counts.index, s_counts.values, color=MAGENTA, alpha=0.8)
    ax.set_xlabel("Trades per Day", fontsize=9, color=GRAY)
    ax.set_ylabel("# of Days", fontsize=9, color=GRAY)
    ax.set_title(f"Short: Trades/Day (Avg={short_per_day.mean():.1f}, Max={short_per_day.max()})", fontsize=10, color=WHITE)
    ax.tick_params(colors=GRAY, labelsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(GRAY)
    ax.spines["bottom"].set_color(GRAY)

    fig4.tight_layout(rect=[0, 0.02, 1, 0.94])
    path4 = os.path.join(OUTPUT_DIR, "r3000_trades_per_day.png")
    fig4.savefig(path4, dpi=150, facecolor=BG, bbox_inches="tight")
    print(f"Saved: {path4}")
    plt.close(fig4)

    # Summary stats for trades per day
    print()
    print("=" * 70)
    print("TRADES PER DAY SUMMARY")
    print("=" * 70)
    print(f"  Combined: {len(trades_per_day):,} active days | Avg {trades_per_day.mean():.1f}/day | "
          f"Max {trades_per_day.max()} | Median {trades_per_day.median():.0f}")
    print(f"  Long:     {len(long_per_day):,} active days | Avg {long_per_day.mean():.1f}/day | "
          f"Max {long_per_day.max()} | Median {long_per_day.median():.0f}")
    print(f"  Short:    {len(short_per_day):,} active days | Avg {short_per_day.mean():.1f}/day | "
          f"Max {short_per_day.max()} | Median {short_per_day.median():.0f}")

    # Percentiles
    print(f"\n  Combined trades/day percentiles:")
    for pct in [25, 50, 75, 90, 95, 99]:
        print(f"    P{pct}: {trades_per_day.quantile(pct/100):.0f} trades")

    # Earnings season clustering
    combined["month"] = combined["date"].dt.month
    monthly = combined.groupby("month").size()
    print(f"\n  Monthly distribution (earnings season = Jan/Feb, Apr/May, Jul/Aug, Oct/Nov):")
    for m in range(1, 13):
        count = monthly.get(m, 0)
        bar = "#" * (count // 20)
        print(f"    Month {m:>2}: {count:>4} trades {bar}")


if __name__ == "__main__":
    main()
