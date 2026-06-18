"""Russell 3000 — Analyze trades by VIX regime for both long and short pullback strategies."""

import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
import numpy as np
import os

SCRIPT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(SCRIPT_DIR, "output", "R3000")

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
    print("Fetching VIX data...")
    vix = yf.Ticker("^VIX").history(start="2014-01-01", end="2026-12-31", interval="1d")
    if vix.index.tz is not None:
        vix.index = vix.index.tz_localize(None)
    vix_close = vix["Close"]
    trading_days = vix_close.index
    print(f"VIX data: {len(vix_close)} days, {vix_close.index.min().date()} to {vix_close.index.max().date()}")

    def get_entry_vix(ann_date_str, entry_day_offset):
        ann_date = pd.Timestamp(ann_date_str)
        idx = trading_days.searchsorted(ann_date)
        target_idx = idx + (entry_day_offset - 1)
        if target_idx < len(trading_days):
            entry_date = trading_days[target_idx]
            if entry_date in vix_close.index:
                return vix_close[entry_date]
        return None

    datasets = []
    long_path = os.path.join(OUT_DIR, "r3000_long_atr_stop_trades.csv")
    short_path = os.path.join(OUT_DIR, "r3000_short_atr_stop_trades.csv")

    if os.path.exists(long_path):
        datasets.append(("R3000 Long", long_path))
    if os.path.exists(short_path):
        datasets.append(("R3000 Short", short_path))

    if not datasets:
        print("No trade files found. Run r3000_atr_stop.py first.")
        return

    buckets = ["<18", "18-25", ">25"]
    lines = []

    def p(s=""):
        lines.append(s)
        print(s)

    for hold_label, max_hold_val in [("1D HOLD", 1), ("5D HOLD", 5), ("10D HOLD", 10)]:
        p(f"\n--- {hold_label} ---")
        for label, csv_path in datasets:
            df = pd.read_csv(csv_path)
            sub = df[df["max_hold"] == max_hold_val].copy()

            vix_vals = [get_entry_vix(row["announcement_date"], row["entry_day"]) for _, row in sub.iterrows()]
            sub["vix"] = vix_vals
            sub = sub.dropna(subset=["vix"])
            sub["vix_bucket"] = sub["vix"].apply(vix_bucket)
            sub["is_loss"] = sub["ret_pct"] <= 0

            p(f"\n{label} ({hold_label}, {len(sub)} trades):")
            for bucket in buckets:
                b = sub[sub["vix_bucket"] == bucket]
                losses = b["is_loss"].sum()
                wins = (~b["is_loss"]).sum()
                total = len(b)
                loss_rate = losses / total * 100 if total else 0
                mean_ret = b["ret_pct"].mean() if total else 0
                p(f"  VIX {bucket:>5}: {total:>4} trades, {losses:>4} losses ({loss_rate:.1f}%), "
                  f"{wins:>4} wins, mean ret: {mean_ret:+.2f}%")

    # Plot — 1D hold for long trades
    if os.path.exists(long_path):
        df_long = pd.read_csv(long_path)
        df1 = df_long[df_long["max_hold"] == 1].copy()
        vix_vals = [get_entry_vix(row["announcement_date"], row["entry_day"]) for _, row in df1.iterrows()]
        df1["vix"] = vix_vals
        df1 = df1.dropna(subset=["vix"])
        df1["vix_bucket"] = df1["vix"].apply(vix_bucket)
        df1["is_loss"] = df1["ret_pct"] <= 0

        fig, ax = plt.subplots(1, 1, figsize=(10, 7))
        fig.patch.set_facecolor(BG)
        fig.suptitle("R3000 Losing Trades by VIX Regime — Pullback-Buy (1D Hold + 1 ATR Stop)",
                     color=WHITE, fontsize=14, fontweight="bold", y=0.97)
        fig.text(0.5, 0.92, "VIX at entry date  |  Loss = return <= 0%",
                 ha="center", fontsize=10, color=DIM)

        x = np.arange(len(buckets))
        bar_w = 0.35
        ax.set_facecolor(CARD)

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
        ax.set_title("Russell 3000 Long", fontsize=13, color=CYAN, fontweight="bold", pad=10)
        ax.legend(fontsize=9, loc="upper left", facecolor=CARD, edgecolor=GRID, labelcolor=TEXT)
        ax.tick_params(colors=TEXT, labelsize=9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color(GRID)
        ax.spines["bottom"].set_color(GRID)
        ax.grid(axis="y", color=GRID, alpha=0.4, linewidth=0.5)
        ax.set_ylim(0, max(max(wins_by_bucket), max(losses_by_bucket)) + 12)

        fig.subplots_adjust(left=0.08, right=0.96, top=0.85, bottom=0.08)
        out_path = os.path.join(OUT_DIR, "r3000_vix_regime_long.png")
        fig.savefig(out_path, dpi=150, facecolor=BG)
        print(f"\nSaved: {out_path}")
        plt.close(fig)

    # Save log
    log_path = os.path.join(OUT_DIR, "r3000_vix_regime_log.txt")
    with open(log_path, "w") as f:
        f.write("\n".join(lines))
    print(f"Log saved: {log_path}")


if __name__ == "__main__":
    main()
