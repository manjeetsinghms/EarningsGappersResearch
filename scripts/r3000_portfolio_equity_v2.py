"""
Russell 3000 - Long & Short Breakout Portfolio with 1% Risk Per Trade (v2)
===========================================================================
Fixes from v1:
  - Minimum risk distance: 0.5% (skip trades where entry-to-stop < 0.5%)
  - Slippage model based on liquidity (Day 0 volume as proxy):
    * High liquidity (vol > 5x avg): 0.05% slippage
    * Normal liquidity (vol 2-5x avg): 0.10% slippage
    * Lower liquidity (vol < 3x avg on D1): 0.15% slippage
    * Also: stocks under $5 get extra 0.10% slippage (wide spreads)

LONG:  Gap >= +5%, positive close Day 0, vol > 2x, D0 close in top 1/3
       Buy Day 1 Open, Stop at Day 0 Close
SHORT: Gap <= -5%, negative close Day 0, vol > 2x, D0 close in bottom 1/3
       Short Day 1 Open, Stop at Day 0 Close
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

MIN_RISK_DIST_PCT = 0.5  # minimum 0.5% between entry and stop
MAX_POS_SIZE = 5.0        # max 5x leverage (1% risk / 0.2% = 5x)


def compute_slippage(row, side):
    """
    Compute slippage in % based on liquidity signals.
    Slippage is applied AGAINST the trade (worse fill on entry AND exit).
    """
    slippage = 0.0

    # Base slippage by volume multiple
    vol_mult = row["volume_multiple"]
    if vol_mult >= 5.0:
        slippage = 0.05  # very liquid
    elif vol_mult >= 3.0:
        slippage = 0.10
    else:
        slippage = 0.15  # less liquid

    # Low-priced stocks have wider spreads
    price = row["day1_open"]
    if price < 5.0:
        slippage += 0.15
    elif price < 10.0:
        slippage += 0.08
    elif price < 20.0:
        slippage += 0.03

    return slippage


def compute_long_trades():
    """Long: gap>=+5%, C>O, vol>2x, D0 close in top 1/3. Buy D1 open, stop D0 close."""
    df = pd.read_csv(BULL_CSV)
    df = df.dropna(subset=["day1_open", "day1_close", "day1_high", "day1_low"])

    # D0 close position filter: top 1/3
    d0_range = df["day0_high"] - df["day0_low"]
    df["day0_range_pos"] = (df["day0_close"] - df["day0_low"]) / d0_range.replace(0, np.nan)
    df = df[df["day0_range_pos"] > 0.667].copy()

    df["date"] = pd.to_datetime(df["reaction_date"])

    # Skip if D1 opens below D0 close (no valid continuation)
    df = df[df["day1_open"] > df["day0_close"]].copy()

    # Compute slippage per trade
    df["slippage_pct"] = df.apply(lambda r: compute_slippage(r, "long"), axis=1)

    # Entry with slippage (buy higher = worse fill)
    df["entry_raw"] = df["day1_open"]
    df["entry"] = df["day1_open"] * (1 + df["slippage_pct"] / 100)
    df["stop"] = df["day0_close"]

    # Risk distance check
    df["risk_dist_pct"] = (df["entry"] - df["stop"]) / df["entry"] * 100

    # Filter: minimum risk distance
    df = df[df["risk_dist_pct"] >= MIN_RISK_DIST_PCT].copy()

    # Stop hit: D1 low <= D0 close
    df["stopped"] = df["day1_low"] <= df["stop"]

    # Returns with slippage on exit too
    # If stopped: exit at stop price minus slippage (stop slippage = worse fill going down)
    # Actually for a stop-loss on a long, you sell at stop or below, so slippage = sell lower
    stop_exit = df["stop"] * (1 - df["slippage_pct"] / 100)
    hold_exit = df["day1_close"] * (1 - df["slippage_pct"] / 100)  # sell at close minus slippage

    df["ret_pct"] = np.where(
        df["stopped"],
        (stop_exit - df["entry"]) / df["entry"] * 100,
        (hold_exit - df["entry"]) / df["entry"] * 100
    )

    # Position sizing: 1% risk per trade
    df["pos_size"] = (1.0 / df["risk_dist_pct"]).clip(upper=MAX_POS_SIZE)
    df["portfolio_ret"] = df["ret_pct"] * df["pos_size"]

    df["side"] = "LONG"
    return df[["date", "ticker", "entry_raw", "entry", "stop", "stopped", "ret_pct",
               "risk_dist_pct", "pos_size", "portfolio_ret", "side", "slippage_pct",
               "day1_close", "day0_close", "gap_pct", "volume_multiple"]].copy()


def compute_short_trades():
    """Short: gap<=-5%, C<O, vol>2x, D0 close in bottom 1/3. Short D1 open, stop D0 close."""
    df = pd.read_csv(BEAR_CSV)
    df = df.dropna(subset=["day1_open", "day1_close", "day1_high", "day1_low"])

    # D0 close position filter: bottom 1/3
    d0_range = df["day0_high"] - df["day0_low"]
    df["day0_range_pos"] = (df["day0_close"] - df["day0_low"]) / d0_range.replace(0, np.nan)
    df = df[df["day0_range_pos"] < 0.333].copy()

    df["date"] = pd.to_datetime(df["reaction_date"])

    # Skip if D1 opens above D0 close (no valid breakdown)
    df = df[df["day1_open"] < df["day0_close"]].copy()

    # Compute slippage
    df["slippage_pct"] = df.apply(lambda r: compute_slippage(r, "short"), axis=1)

    # Entry with slippage (short lower = worse fill)
    df["entry_raw"] = df["day1_open"]
    df["entry"] = df["day1_open"] * (1 - df["slippage_pct"] / 100)
    df["stop"] = df["day0_close"]

    # Risk distance: stop is above entry for shorts
    df["risk_dist_pct"] = (df["stop"] - df["entry"]) / df["entry"] * 100

    # Filter: minimum risk distance
    df = df[df["risk_dist_pct"] >= MIN_RISK_DIST_PCT].copy()

    # Stop hit: D1 high >= D0 close
    df["stopped"] = df["day1_high"] >= df["stop"]

    # Returns with slippage on exit
    # Stopped: buy to cover at stop + slippage (worse fill going up)
    stop_exit = df["stop"] * (1 + df["slippage_pct"] / 100)
    hold_exit = df["day1_close"] * (1 + df["slippage_pct"] / 100)  # cover at close + slippage

    df["ret_pct"] = np.where(
        df["stopped"],
        (df["entry"] - stop_exit) / df["entry"] * 100,
        (df["entry"] - hold_exit) / df["entry"] * 100
    )

    # Position sizing
    df["pos_size"] = (1.0 / df["risk_dist_pct"]).clip(upper=MAX_POS_SIZE)
    df["portfolio_ret"] = df["ret_pct"] * df["pos_size"]

    df["side"] = "SHORT"
    return df[["date", "ticker", "entry_raw", "entry", "stop", "stopped", "ret_pct",
               "risk_dist_pct", "pos_size", "portfolio_ret", "side", "slippage_pct",
               "day1_close", "day0_close", "gap_pct", "volume_multiple"]].copy()


def get_spx_returns(start_date, end_date):
    """Get SPX daily returns for benchmark."""
    spx = yf.Ticker("^GSPC").history(start=start_date, end=end_date, interval="1d")
    if spx.index.tz is not None:
        spx.index = spx.index.tz_localize(None)
    spx["ret"] = spx["Close"].pct_change() * 100
    spx["cumul"] = spx["ret"].cumsum()
    return spx


def print_stats(trades, label):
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

    # Portfolio stats
    port_winners = trades["portfolio_ret"] > 0
    port_avg = trades["portfolio_ret"].mean()
    port_cumul = trades["portfolio_ret"].sum()
    port_pf_w = trades[port_winners]["portfolio_ret"].sum() if port_winners.any() else 0
    port_pf_l = abs(trades[~port_winners]["portfolio_ret"].sum()) if (~port_winners).any() else 1
    port_pf = port_pf_w / port_pf_l if port_pf_l > 0 else 999

    # Max drawdown on portfolio equity
    eq = trades["portfolio_ret"].cumsum()
    running_max = eq.cummax()
    dd = eq - running_max
    max_dd = dd.min()

    # Not stopped
    ns = trades[~trades["stopped"]]
    ns_wr = (ns["ret_pct"] > 0).mean() * 100 if len(ns) > 0 else 0
    ns_avg = ns["ret_pct"].mean() if len(ns) > 0 else 0

    print(f"\n{'='*70}")
    print(f"  {label}")
    print(f"{'='*70}")
    print(f"  Trades:            {n:,}")
    print(f"  Stopped Out:       {n_stopped:,} ({n_stopped/n*100:.1f}%)")
    print(f"  Not Stopped:       {n - n_stopped:,} ({(n-n_stopped)/n*100:.1f}%)")
    print(f"  Avg Slippage:      {trades['slippage_pct'].mean():.3f}% per side")
    print(f"  --- Raw Returns (equal size, after slippage) ---")
    print(f"  Win Rate:          {wr:.1f}%")
    print(f"  Avg Return:        {avg_ret:+.3f}%")
    print(f"  Avg Winner:        {avg_win:+.2f}%")
    print(f"  Avg Loser:         {avg_loss:.2f}%")
    print(f"  Profit Factor:     {pf:.2f}")
    print(f"  Cumulative:        {cumul:+.1f}%")
    print(f"  --- 1% Risk Per Trade (min 0.5% risk dist, max {MAX_POS_SIZE}x) ---")
    print(f"  Avg Risk Dist:     {trades['risk_dist_pct'].mean():.2f}%")
    print(f"  Avg Pos Size:      {trades['pos_size'].mean():.2f}x")
    print(f"  Port Avg Ret:      {port_avg:+.3f}%")
    print(f"  Port PF:           {port_pf:.2f}")
    print(f"  Port Cumulative:   {port_cumul:+.1f}%")
    print(f"  Port Max Drawdown: {max_dd:.1f}%")
    print(f"  --- When NOT Stopped ---")
    print(f"  N: {len(ns):,} ({len(ns)/n*100:.1f}%) | WR: {ns_wr:.1f}% | Avg: {ns_avg:+.2f}%")


def main():
    print("=" * 70)
    print("  EARNINGS GAP PORTFOLIO v2 - With Slippage & Min Risk Distance")
    print("  1% Risk Per Trade | Min Risk Dist 0.5% | Max Leverage 5x")
    print("  Slippage: 0.05-0.30% per side based on liquidity + price")
    print("=" * 70)

    # Compute trades
    longs = compute_long_trades()
    shorts = compute_short_trades()

    print(f"\nLong trades (after filters): {len(longs):,}")
    print(f"Short trades (after filters): {len(shorts):,}")
    print(f"  Avg long slippage: {longs['slippage_pct'].mean():.3f}%")
    print(f"  Avg short slippage: {shorts['slippage_pct'].mean():.3f}%")

    # Print stats
    print_stats(longs, "LONG: Buy D1 Open, Stop D0 Close (w/ slippage)")
    print_stats(shorts, "SHORT: Short D1 Open, Stop D0 Close (w/ slippage)")

    # Combined
    combined = pd.concat([longs, shorts], ignore_index=True)
    combined = combined.sort_values("date").reset_index(drop=True)
    print_stats(combined, "COMBINED PORTFOLIO (Long + Short, w/ slippage)")

    # SPX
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

    # --- SLIDES ---
    BG = "#181C20"
    CARD = "#23272E"
    GREEN = "#4CAF50"
    RED = "#EF5350"
    GOLD = "#FFD700"
    WHITE = "#FFFFFF"
    GRAY = "#B0B0B0"
    CYAN = "#00E5FF"
    MAGENTA = "#FF4081"

    # Slide 1: Long vs SPX
    fig1, ax1 = plt.subplots(1, 1, figsize=(16, 9), facecolor=BG)
    ax1.set_facecolor(CARD)
    ax1.plot(longs_sorted["date"].values, longs_sorted["cumul_port"].values,
             color=CYAN, linewidth=1.5, label=f"Long Strategy ({longs_sorted['cumul_port'].iloc[-1]:+.0f}%)")
    spx_a = spx.loc[spx.index >= longs_sorted["date"].min()]
    if len(spx_a) > 0:
        ax1.plot(spx_a.index, spx_a["cumul"].values,
                 color=GRAY, linewidth=1.2, alpha=0.7, label=f"SPX Buy & Hold ({spx_a['cumul'].iloc[-1]:+.0f}%)")
    ax1.axhline(0, color=GRAY, linewidth=0.5, alpha=0.3)
    ax1.set_title("BULLISH GAP BREAKOUT - 1% Risk/Trade (w/ Slippage)", fontsize=16, color=WHITE, fontweight="bold", pad=15)
    ax1.set_xlabel("Date", fontsize=10, color=GRAY)
    ax1.set_ylabel("Cumulative Return (%)", fontsize=10, color=GRAY)
    ax1.legend(fontsize=11, loc="upper left", facecolor=CARD, edgecolor=GRAY, labelcolor=WHITE)
    ax1.tick_params(colors=GRAY, labelsize=8)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.spines["left"].set_color(GRAY)
    ax1.spines["bottom"].set_color(GRAY)
    ax1.grid(axis="y", color=GRAY, alpha=0.2)
    l_pf_w = longs[longs["portfolio_ret"] > 0]["portfolio_ret"].sum()
    l_pf_l = abs(longs[longs["portfolio_ret"] <= 0]["portfolio_ret"].sum())
    l_pf = l_pf_w / l_pf_l if l_pf_l > 0 else 999
    fig1.text(0.5, 0.02,
              f"N={len(longs):,} | WR={(longs['ret_pct']>0).mean()*100:.0f}% | "
              f"PF={l_pf:.2f} | Stop%={longs['stopped'].mean()*100:.0f}% | "
              f"Avg Slip={longs['slippage_pct'].mean():.2f}% | Min Risk=0.5% | Max Lev={MAX_POS_SIZE}x",
              ha="center", fontsize=9, color=GRAY)
    fig1.tight_layout(rect=[0, 0.04, 1, 0.96])
    path1 = os.path.join(OUTPUT_DIR, "r3000_long_breakout_vs_spx.png")
    fig1.savefig(path1, dpi=150, facecolor=BG, bbox_inches="tight")
    print(f"\nSaved: {path1}")
    plt.close(fig1)

    # Slide 2: Short vs SPX
    fig2, ax2 = plt.subplots(1, 1, figsize=(16, 9), facecolor=BG)
    ax2.set_facecolor(CARD)
    ax2.plot(shorts_sorted["date"].values, shorts_sorted["cumul_port"].values,
             color=MAGENTA, linewidth=1.5, label=f"Short Strategy ({shorts_sorted['cumul_port'].iloc[-1]:+.0f}%)")
    spx_s = spx.loc[spx.index >= shorts_sorted["date"].min()]
    if len(spx_s) > 0:
        ax2.plot(spx_s.index, spx_s["cumul"].values,
                 color=GRAY, linewidth=1.2, alpha=0.7, label=f"SPX Buy & Hold ({spx_s['cumul'].iloc[-1]:+.0f}%)")
    ax2.axhline(0, color=GRAY, linewidth=0.5, alpha=0.3)
    ax2.set_title("BEARISH GAP BREAKDOWN - 1% Risk/Trade (w/ Slippage)", fontsize=16, color=WHITE, fontweight="bold", pad=15)
    ax2.set_xlabel("Date", fontsize=10, color=GRAY)
    ax2.set_ylabel("Cumulative Return (%)", fontsize=10, color=GRAY)
    ax2.legend(fontsize=11, loc="upper left", facecolor=CARD, edgecolor=GRAY, labelcolor=WHITE)
    ax2.tick_params(colors=GRAY, labelsize=8)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.spines["left"].set_color(GRAY)
    ax2.spines["bottom"].set_color(GRAY)
    ax2.grid(axis="y", color=GRAY, alpha=0.2)
    s_pf_w = shorts[shorts["portfolio_ret"] > 0]["portfolio_ret"].sum()
    s_pf_l = abs(shorts[shorts["portfolio_ret"] <= 0]["portfolio_ret"].sum())
    s_pf = s_pf_w / s_pf_l if s_pf_l > 0 else 999
    fig2.text(0.5, 0.02,
              f"N={len(shorts):,} | WR={(shorts['ret_pct']>0).mean()*100:.0f}% | "
              f"PF={s_pf:.2f} | Stop%={shorts['stopped'].mean()*100:.0f}% | "
              f"Avg Slip={shorts['slippage_pct'].mean():.2f}% | Min Risk=0.5% | Max Lev={MAX_POS_SIZE}x",
              ha="center", fontsize=9, color=GRAY)
    fig2.tight_layout(rect=[0, 0.04, 1, 0.96])
    path2 = os.path.join(OUTPUT_DIR, "r3000_short_breakdown_vs_spx.png")
    fig2.savefig(path2, dpi=150, facecolor=BG, bbox_inches="tight")
    print(f"Saved: {path2}")
    plt.close(fig2)

    # Slide 3: Combined
    fig3, ax3 = plt.subplots(1, 1, figsize=(16, 9), facecolor=BG)
    ax3.set_facecolor(CARD)
    ax3.plot(combined["date"].values, combined["cumul_port"].values,
             color=GOLD, linewidth=1.5, label=f"Combined L+S ({combined['cumul_port'].iloc[-1]:+.0f}%)")
    ax3.plot(longs_sorted["date"].values, longs_sorted["cumul_port"].values,
             color=CYAN, linewidth=0.8, alpha=0.5, label=f"Long Only ({longs_sorted['cumul_port'].iloc[-1]:+.0f}%)")
    ax3.plot(shorts_sorted["date"].values, shorts_sorted["cumul_port"].values,
             color=MAGENTA, linewidth=0.8, alpha=0.5, label=f"Short Only ({shorts_sorted['cumul_port'].iloc[-1]:+.0f}%)")
    spx_c = spx.loc[spx.index >= combined["date"].min()]
    if len(spx_c) > 0:
        ax3.plot(spx_c.index, spx_c["cumul"].values,
                 color=GRAY, linewidth=1.2, alpha=0.7, label=f"SPX ({spx_c['cumul'].iloc[-1]:+.0f}%)")
    ax3.axhline(0, color=GRAY, linewidth=0.5, alpha=0.3)
    ax3.set_title("COMBINED EARNINGS GAP PORTFOLIO - 1% Risk/Trade (w/ Slippage)", fontsize=16, color=WHITE, fontweight="bold", pad=15)
    ax3.set_xlabel("Date", fontsize=10, color=GRAY)
    ax3.set_ylabel("Cumulative Return (%)", fontsize=10, color=GRAY)
    ax3.legend(fontsize=10, loc="upper left", facecolor=CARD, edgecolor=GRAY, labelcolor=WHITE)
    ax3.tick_params(colors=GRAY, labelsize=8)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    ax3.spines["left"].set_color(GRAY)
    ax3.spines["bottom"].set_color(GRAY)
    ax3.grid(axis="y", color=GRAY, alpha=0.2)
    c_pf_w = combined[combined["portfolio_ret"] > 0]["portfolio_ret"].sum()
    c_pf_l = abs(combined[combined["portfolio_ret"] <= 0]["portfolio_ret"].sum())
    c_pf = c_pf_w / c_pf_l if c_pf_l > 0 else 999
    eq = combined["portfolio_ret"].cumsum()
    max_dd = (eq - eq.cummax()).min()
    fig3.text(0.5, 0.02,
              f"N={len(combined):,} | WR={(combined['ret_pct']>0).mean()*100:.0f}% | "
              f"PF={c_pf:.2f} | MaxDD={max_dd:.0f}% | "
              f"Slippage model: 0.05-0.30%/side by liquidity & price",
              ha="center", fontsize=9, color=GRAY)
    fig3.tight_layout(rect=[0, 0.04, 1, 0.96])
    path3 = os.path.join(OUTPUT_DIR, "r3000_combined_portfolio_vs_spx.png")
    fig3.savefig(path3, dpi=150, facecolor=BG, bbox_inches="tight")
    print(f"Saved: {path3}")
    plt.close(fig3)

    # Slide 4: Trades per day
    trades_per_day = combined.groupby("date").size()
    long_per_day = longs_sorted.groupby("date").size()
    short_per_day = shorts_sorted.groupby("date").size()

    fig4, axes = plt.subplots(2, 2, figsize=(16, 10), facecolor=BG)
    fig4.suptitle("TRADE FREQUENCY - What to Expect", fontsize=16, color=WHITE, fontweight="bold", y=0.96)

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

    # Trades per day summary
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

    print(f"\n  Combined trades/day percentiles:")
    for pct in [25, 50, 75, 90, 95, 99]:
        print(f"    P{pct}: {trades_per_day.quantile(pct/100):.0f} trades")

    # Slippage impact summary
    print()
    print("=" * 70)
    print("SLIPPAGE IMPACT")
    print("=" * 70)
    print(f"  Avg slippage (long):  {longs['slippage_pct'].mean():.3f}% per side ({longs['slippage_pct'].mean()*2:.3f}% round-trip)")
    print(f"  Avg slippage (short): {shorts['slippage_pct'].mean():.3f}% per side ({shorts['slippage_pct'].mean()*2:.3f}% round-trip)")
    print(f"  Trades with price < $5:  Long {(longs['entry_raw']<5).sum():,} | Short {(shorts['entry_raw']<5).sum():,}")
    print(f"  Trades with price < $10: Long {(longs['entry_raw']<10).sum():,} | Short {(shorts['entry_raw']<10).sum():,}")


if __name__ == "__main__":
    main()
