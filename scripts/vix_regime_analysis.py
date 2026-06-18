"""Analyze losing trades by VIX regime for pullback-buy strategy."""

import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
import numpy as np
import os
import shutil

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output")

BG = "#181C20"
CARD = "#23272E"
TEXT = "#E0E0E0"
GRID = "#333840"
CYAN = "#00E5FF"
GREEN = "#69F0AE"
AMBER = "#FFD740"
RED = "#FF5252"
DIM = "#888888"
WHITE = "#FFFFFF"


def vix_bucket(v):
    if v < 18:
        return "<18"
    elif v <= 25:
        return "18-25"
    else:
        return ">25"


def main():
    # Fetch VIX history
    print("Fetching VIX data...")
    vix = yf.Ticker("^VIX").history(start="2014-01-01", end="2026-06-12", interval="1d")
    if vix.index.tz is not None:
        vix.index = vix.index.tz_localize(None)
    vix_close = vix["Close"]
    print(f"VIX data: {len(vix_close)} days, {vix_close.index.min().date()} to {vix_close.index.max().date()}")

    trading_days = vix_close.index

    def get_entry_vix(ann_date_str, entry_day_offset):
        ann_date = pd.Timestamp(ann_date_str)
        idx = trading_days.searchsorted(ann_date)
        target_idx = idx + (entry_day_offset - 1)
        if target_idx < len(trading_days):
            entry_date = trading_days[target_idx]
            if entry_date in vix_close.index:
                return vix_close[entry_date]
        return None

    datasets = [
        ("S&P 100", os.path.join(OUT_DIR, "sp100_pullback_atr_stop_trades_v2.csv")),
        ("Nasdaq-100", os.path.join(OUT_DIR, "ndx100_pullback_atr_stop_trades_v2.csv")),
    ]

    buckets = ["<18", "18-25", ">25"]

    # Print stats for both hold periods
    for hold_label, max_hold_val in [("1D HOLD", 1), ("5D HOLD", 5)]:
        print(f"\n--- {hold_label} ---")
        for label, csv_path in datasets:
            df = pd.read_csv(csv_path)
            sub = df[df["max_hold"] == max_hold_val].copy()

            vix_vals = [get_entry_vix(row["announcement_date"], row["entry_day"]) for _, row in sub.iterrows()]
            sub["vix"] = vix_vals
            sub = sub.dropna(subset=["vix"])
            sub["vix_bucket"] = sub["vix"].apply(vix_bucket)
            sub["is_loss"] = sub["ret_pct"] <= 0

            print(f"\n{label} ({hold_label}, {len(sub)} trades):")
            for bucket in buckets:
                b = sub[sub["vix_bucket"] == bucket]
                losses = b["is_loss"].sum()
                wins = (~b["is_loss"]).sum()
                total = len(b)
                loss_rate = losses / total * 100 if total else 0
                mean_ret = b["ret_pct"].mean() if total else 0
                print(f"  VIX {bucket:>5}: {total:>3} trades, {losses:>3} losses ({loss_rate:.1f}%), "
                      f"{wins:>3} wins, mean ret: {mean_ret:+.2f}%")

    # Plot — 1D hold
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    fig.patch.set_facecolor(BG)
    fig.suptitle("Losing Trades by VIX Regime \u2014 Pullback-Buy Strategy (1D Hold + 1 ATR Stop)",
                 color=WHITE, fontsize=14, fontweight="bold", y=0.97)
    fig.text(0.5, 0.92, "VIX at entry date  |  Loss = return \u2264 0%",
             ha="center", fontsize=10, color=DIM)

    x = np.arange(len(buckets))
    bar_w = 0.35

    for ax_i, (label, csv_path) in enumerate(datasets):
        ax = axes[ax_i]
        ax.set_facecolor(CARD)

        df = pd.read_csv(csv_path)
        df1 = df[df["max_hold"] == 1].copy()
        vix_vals = [get_entry_vix(row["announcement_date"], row["entry_day"]) for _, row in df1.iterrows()]
        df1["vix"] = vix_vals
        df1 = df1.dropna(subset=["vix"])
        df1["vix_bucket"] = df1["vix"].apply(vix_bucket)
        df1["is_loss"] = df1["ret_pct"] <= 0

        losses_by_bucket = []
        wins_by_bucket = []
        loss_rates = []
        totals = []

        for bucket in buckets:
            b = df1[df1["vix_bucket"] == bucket]
            l_count = b["is_loss"].sum()
            w_count = (~b["is_loss"]).sum()
            losses_by_bucket.append(l_count)
            wins_by_bucket.append(w_count)
            totals.append(len(b))
            loss_rates.append(l_count / len(b) * 100 if len(b) > 0 else 0)

        ax.bar(x - bar_w / 2, wins_by_bucket, bar_w, label="Wins", color=GREEN, alpha=0.8)
        ax.bar(x + bar_w / 2, losses_by_bucket, bar_w, label="Losses", color=RED, alpha=0.8)

        for i in range(len(buckets)):
            ax.text(x[i] - bar_w / 2, wins_by_bucket[i] + 0.5, str(wins_by_bucket[i]),
                    ha="center", fontsize=10, color=GREEN, fontweight="bold")
            ax.text(x[i] + bar_w / 2, losses_by_bucket[i] + 0.5, str(losses_by_bucket[i]),
                    ha="center", fontsize=10, color=RED, fontweight="bold")
            ax.text(x[i], max(wins_by_bucket[i], losses_by_bucket[i]) + 3,
                    f"Loss Rate: {loss_rates[i]:.0f}%\n(n={totals[i]})",
                    ha="center", fontsize=9, color=WHITE, fontweight="bold")

        ax.set_xticks(x)
        ax.set_xticklabels([f"VIX {b}" for b in buckets], fontsize=11, color=TEXT)
        ax.set_ylabel("Number of Trades", fontsize=10, color=TEXT)
        ax.set_title(label, fontsize=13, color=CYAN, fontweight="bold", pad=10)
        ax.legend(fontsize=9, loc="upper left", facecolor=CARD, edgecolor=GRID, labelcolor=TEXT)
        ax.tick_params(colors=TEXT, labelsize=9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color(GRID)
        ax.spines["bottom"].set_color(GRID)
        ax.grid(axis="y", color=GRID, alpha=0.4, linewidth=0.5)
        ax.set_ylim(0, max(max(wins_by_bucket), max(losses_by_bucket)) + 12)

    fig.subplots_adjust(left=0.06, right=0.96, top=0.85, bottom=0.08, wspace=0.2)
    out_path = os.path.join(OUT_DIR, "analysis", "vix_regime_losing_trades.png")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=150, facecolor=BG)
    print(f"\nSaved: {out_path}")
    plt.close(fig)

    # Copy to ndx100 folder too
    ndx_dir = os.path.join(OUT_DIR, "analysis_ndx100")
    os.makedirs(ndx_dir, exist_ok=True)
    shutil.copy(out_path, os.path.join(ndx_dir, "vix_regime_losing_trades.png"))
    print("Copied to analysis_ndx100/")


if __name__ == "__main__":
    main()
