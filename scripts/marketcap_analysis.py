"""
Market Cap Bucket Analysis for Pullback-Buy Strategy.
1. Fetch market caps, bucket S&P 500 into tiers
2. Run strategy performance by bucket (same thresholds)
3. Parameter grid search within weaker buckets
"""

import pandas as pd
import numpy as np
import yfinance as yf
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import time
import os
import json

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output")
ANALYSIS_DIR = os.path.join(OUT_DIR, "analysis_sp500")
MCAP_CACHE = os.path.join(OUT_DIR, "sp500_marketcap_cache.json")

BG = "#181C20"
CARD = "#23272E"
TEXT = "#E0E0E0"
GRID = "#333840"
DIM = "#888888"
CYAN = "#00E5FF"
GREEN = "#69F0AE"
AMBER = "#FFD740"
RED = "#FF5252"
MAGENTA = "#FF4081"
WHITE = "#FFFFFF"
BLUE = "#448AFF"


def fetch_market_caps(tickers, use_cache=True):
    """Fetch market caps for all tickers, with caching."""
    if use_cache and os.path.exists(MCAP_CACHE):
        with open(MCAP_CACHE, "r") as f:
            cached = json.load(f)
        # Check if we have most tickers
        missing = [t for t in tickers if t not in cached]
        if len(missing) < 20:
            print(f"Using cached market caps ({len(cached)} tickers, {len(missing)} missing)")
            if missing:
                new_caps = _fetch_batch(missing)
                cached.update(new_caps)
                with open(MCAP_CACHE, "w") as f:
                    json.dump(cached, f)
            return cached

    print(f"Fetching market caps for {len(tickers)} tickers...")
    caps = _fetch_batch(tickers)
    with open(MCAP_CACHE, "w") as f:
        json.dump(caps, f)
    return caps


def _fetch_batch(tickers):
    caps = {}
    for i, t in enumerate(tickers):
        try:
            info = yf.Ticker(t).info
            mcap = info.get("marketCap", 0)
            if mcap:
                caps[t] = mcap
        except Exception:
            pass
        if (i + 1) % 20 == 0:
            print(f"  ... {i+1}/{len(tickers)} market caps fetched")
        time.sleep(0.2)
    return caps


def mcap_bucket(mcap_billions):
    """Bucket by market cap in billions."""
    if mcap_billions >= 200:
        return "Mega (>$200B)"
    elif mcap_billions >= 50:
        return "Large ($50-200B)"
    elif mcap_billions >= 15:
        return "Mid ($15-50B)"
    else:
        return "Small (<$15B)"


def run_strategy(df, gap_min, vol_min, max_hold=1):
    """Run pullback-buy strategy on pre-fetched trade data, return stats dict."""
    sub = df[(df["gap_pct"].abs() > gap_min) & (df["volume_multiple"] > vol_min)]
    sub = sub[sub["max_hold"] == max_hold]

    if len(sub) < 5:
        return None

    rets = sub["ret_pct"]
    n = len(rets)
    winners = (rets > 0).sum()
    losers = (rets <= 0).sum()
    win_rate = winners / n * 100
    mean_ret = rets.mean()
    gross_wins = rets[rets > 0].sum()
    gross_losses = abs(rets[rets <= 0].sum())
    pf = gross_wins / gross_losses if gross_losses > 0 else float("inf")
    sharpe = (rets.mean() / rets.std() * np.sqrt(252 / max_hold)) if rets.std() > 0 else 0.0
    stopped = sub["stopped_out"].sum() if "stopped_out" in sub.columns else 0

    return {
        "trades": n,
        "win_rate": round(win_rate, 1),
        "mean_ret": round(mean_ret, 2),
        "pf": round(pf, 2),
        "sharpe": round(sharpe, 2),
        "cumulative": round(rets.sum(), 1),
        "stopped_pct": round(stopped / n * 100, 1) if n > 0 else 0,
    }


def style_ax(ax):
    ax.set_facecolor(CARD)
    ax.tick_params(colors=TEXT, labelsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(GRID)
    ax.grid(axis="y", color=GRID, alpha=0.5, linewidth=0.5)


def main():
    # Load trade data
    trades_csv = os.path.join(OUT_DIR, "sp500_pullback_atr_stop_trades.csv")
    tdf = pd.read_csv(trades_csv)
    print(f"Loaded {len(tdf)} trade records")

    # Load database for gap/volume info
    db_csv = os.path.join(OUT_DIR, "sp500_earnings_gappers.csv")
    db = pd.read_csv(db_csv)

    # Get unique tickers from trades
    all_tickers = sorted(tdf["ticker"].unique())
    print(f"Tickers in trade data: {len(all_tickers)}")

    # Fetch market caps
    mcaps = fetch_market_caps(all_tickers)
    print(f"Got market caps for {len(mcaps)} tickers")

    # Add market cap to trades
    tdf["mcap"] = tdf["ticker"].map(mcaps)
    tdf["mcap_b"] = tdf["mcap"] / 1e9  # billions
    tdf = tdf.dropna(subset=["mcap"])
    tdf["bucket"] = tdf["mcap_b"].apply(mcap_bucket)
    print(f"Trades with market cap data: {len(tdf)}")

    buckets_ordered = ["Mega (>$200B)", "Large ($50-200B)", "Mid ($15-50B)", "Small (<$15B)"]
    bucket_colors = [GREEN, CYAN, AMBER, RED]

    # ====================================================================
    # PART 1: Performance by market cap bucket (current thresholds)
    # ====================================================================
    print("\n" + "=" * 70)
    print("  PART 1: STRATEGY PERFORMANCE BY MARKET CAP BUCKET")
    print("  Thresholds: gap >3%, vol >1.5x, 1-day hold")
    print("=" * 70)

    bucket_stats = {}
    for bucket in buckets_ordered:
        bdata = tdf[tdf["bucket"] == bucket]
        stats = run_strategy(bdata, gap_min=3, vol_min=1.5, max_hold=1)
        bucket_stats[bucket] = stats
        if stats:
            tickers_in = bdata["ticker"].nunique()
            print(f"\n  {bucket} ({tickers_in} tickers):")
            print(f"    Trades:       {stats['trades']}")
            print(f"    Win Rate:     {stats['win_rate']}%")
            print(f"    Mean Return:  {stats['mean_ret']:+.2f}%")
            print(f"    Profit Factor:{stats['pf']:.2f}")
            print(f"    Sharpe:       {stats['sharpe']:.2f}")
            print(f"    Cumulative:   {stats['cumulative']:+.1f}%")
            print(f"    Stopped Out:  {stats['stopped_pct']:.1f}%")
        else:
            print(f"\n  {bucket}: insufficient trades")

    # Also check 5D and 10D for each bucket
    for max_hold in [5, 10]:
        print(f"\n  --- {max_hold}-Day Hold ---")
        for bucket in buckets_ordered:
            bdata = tdf[tdf["bucket"] == bucket]
            stats = run_strategy(bdata, gap_min=3, vol_min=1.5, max_hold=max_hold)
            if stats:
                print(f"    {bucket}: {stats['trades']} trades, "
                      f"WR {stats['win_rate']}%, Sharpe {stats['sharpe']:.2f}, "
                      f"PF {stats['pf']:.2f}, Cumul {stats['cumulative']:+.1f}%")

    # ====================================================================
    # PART 2: Parameter grid search by bucket
    # ====================================================================
    print("\n\n" + "=" * 70)
    print("  PART 2: PARAMETER GRID SEARCH BY MARKET CAP BUCKET")
    print("  1-Day Hold  |  Searching gap and volume thresholds")
    print("=" * 70)

    gap_thresholds = [3, 5, 7]
    vol_thresholds = [1.5, 2.0, 3.0, 5.0]

    grid_results = {}
    for bucket in buckets_ordered:
        bdata = tdf[tdf["bucket"] == bucket]
        grid_results[bucket] = {}
        print(f"\n  {bucket}:")
        print(f"    {'Gap':>5} {'Vol':>5} {'Trades':>7} {'WR':>6} {'Mean':>7} {'PF':>6} {'Sharpe':>7} {'Cumul':>8}")
        print("    " + "-" * 55)

        for gap in gap_thresholds:
            for vol in vol_thresholds:
                stats = run_strategy(bdata, gap_min=gap, vol_min=vol, max_hold=1)
                key = f"g{gap}_v{vol}"
                grid_results[bucket][key] = stats
                if stats and stats["trades"] >= 5:
                    print(f"    {gap:>4}% {vol:>4.1f}x {stats['trades']:>7} "
                          f"{stats['win_rate']:>5.1f}% {stats['mean_ret']:>+6.2f}% "
                          f"{stats['pf']:>5.2f} {stats['sharpe']:>+6.2f} "
                          f"{stats['cumulative']:>+7.1f}%")
                else:
                    trades_n = stats["trades"] if stats else 0
                    print(f"    {gap:>4}% {vol:>4.1f}x {trades_n:>7}   (insufficient)")

    # ====================================================================
    # CHARTS
    # ====================================================================
    os.makedirs(ANALYSIS_DIR, exist_ok=True)

    # Chart 1: Performance by market cap bucket (1D hold)
    fig, axes = plt.subplots(1, 4, figsize=(18, 6))
    fig.patch.set_facecolor(BG)
    fig.suptitle("Pullback-Buy Strategy by Market Cap — S&P 500 (1-Day Hold)",
                 color=WHITE, fontsize=14, fontweight="bold", y=0.97)
    fig.text(0.5, 0.92, "Gap >3%  |  Vol >1.5x  |  1 ATR Stop",
             ha="center", fontsize=10, color=DIM)

    metrics = ["win_rate", "sharpe", "pf", "cumulative"]
    metric_labels = ["Win Rate (%)", "Sharpe Ratio", "Profit Factor", "Cumulative Return (%)"]
    ref_lines = [50, 0, 1.0, 0]

    for ax_i, (metric, label, ref) in enumerate(zip(metrics, metric_labels, ref_lines)):
        ax = axes[ax_i]
        style_ax(ax)

        vals = []
        colors = []
        labels = []
        for bi, bucket in enumerate(buckets_ordered):
            stats = bucket_stats.get(bucket)
            if stats:
                vals.append(stats[metric])
                colors.append(bucket_colors[bi])
                labels.append(bucket.split(" ")[0])
            else:
                vals.append(0)
                colors.append(DIM)
                labels.append(bucket.split(" ")[0])

        x = np.arange(len(vals))
        bars = ax.bar(x, vals, 0.6, color=colors, alpha=0.85)

        for bar, v in zip(bars, vals):
            y_off = 0.5 if v >= 0 else -2
            ax.text(bar.get_x() + bar.get_width() / 2, v + y_off,
                    f"{v:.1f}" if metric != "pf" else f"{v:.2f}",
                    ha="center", fontsize=9, color=WHITE, fontweight="bold")

        ax.axhline(ref, color=AMBER, linewidth=1, linestyle="--", alpha=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8, color=TEXT)
        ax.set_title(label, fontsize=10, color=TEXT, fontweight="bold", pad=8)

    fig.subplots_adjust(left=0.05, right=0.97, top=0.85, bottom=0.1, wspace=0.3)
    path1 = os.path.join(ANALYSIS_DIR, "sp500_marketcap_bucket_performance.png")
    fig.savefig(path1, dpi=150, facecolor=BG)
    print(f"\nSaved: {path1}")
    plt.close(fig)

    # Chart 2: Grid search heatmaps for each bucket
    fig, axes = plt.subplots(1, 4, figsize=(20, 6))
    fig.patch.set_facecolor(BG)
    fig.suptitle("Optimal Thresholds by Market Cap — Sharpe Ratio Heatmap (1-Day Hold)",
                 color=WHITE, fontsize=14, fontweight="bold", y=0.97)

    for ax_i, bucket in enumerate(buckets_ordered):
        ax = axes[ax_i]
        ax.set_facecolor(CARD)

        sharpe_grid = np.full((len(gap_thresholds), len(vol_thresholds)), np.nan)
        for gi, gap in enumerate(gap_thresholds):
            for vi, vol in enumerate(vol_thresholds):
                key = f"g{gap}_v{vol}"
                stats = grid_results[bucket].get(key)
                if stats and stats["trades"] >= 5:
                    sharpe_grid[gi, vi] = stats["sharpe"]

        im = ax.imshow(sharpe_grid, cmap="RdYlGn", aspect="auto",
                       vmin=-2, vmax=5, origin="upper")

        # Annotate cells
        for gi in range(len(gap_thresholds)):
            for vi in range(len(vol_thresholds)):
                val = sharpe_grid[gi, vi]
                if not np.isnan(val):
                    key = f"g{gap_thresholds[gi]}_v{vol_thresholds[vi]}"
                    stats = grid_results[bucket].get(key)
                    n = stats["trades"] if stats else 0
                    color = WHITE if abs(val) < 2 else "black"
                    ax.text(vi, gi, f"{val:.1f}\n(n={n})",
                            ha="center", va="center", fontsize=8,
                            color=color, fontweight="bold")
                else:
                    ax.text(vi, gi, "n/a", ha="center", va="center",
                            fontsize=8, color=DIM)

        ax.set_xticks(range(len(vol_thresholds)))
        ax.set_xticklabels([f"{v:.1f}x" for v in vol_thresholds], fontsize=8, color=TEXT)
        ax.set_yticks(range(len(gap_thresholds)))
        ax.set_yticklabels([f"{g}%" for g in gap_thresholds], fontsize=8, color=TEXT)
        ax.set_xlabel("Volume Threshold", fontsize=9, color=TEXT)
        if ax_i == 0:
            ax.set_ylabel("Gap Threshold", fontsize=9, color=TEXT)
        ax.set_title(bucket.split(" ")[0] + "\n" + bucket.split(" ", 1)[1],
                     fontsize=10, color=bucket_colors[ax_i], fontweight="bold", pad=8)
        ax.tick_params(colors=TEXT)

    fig.subplots_adjust(left=0.05, right=0.92, top=0.82, bottom=0.12, wspace=0.3)
    cbar = fig.colorbar(im, ax=axes.tolist(), shrink=0.8, pad=0.02)
    cbar.set_label("Sharpe Ratio", color=TEXT, fontsize=10)
    cbar.ax.tick_params(colors=TEXT)

    path2 = os.path.join(ANALYSIS_DIR, "sp500_marketcap_threshold_heatmap.png")
    fig.savefig(path2, dpi=150, facecolor=BG)
    print(f"Saved: {path2}")
    plt.close(fig)

    print("\nDone.")


if __name__ == "__main__":
    main()
