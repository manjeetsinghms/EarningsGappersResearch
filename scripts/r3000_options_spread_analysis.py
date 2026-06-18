"""
Russell 3000: Options Spread Analysis on Weak Day-0 Close
==========================================================
Weak long close -> sell call spread at day-0 high
Weak short close -> sell put spread at day-0 low

Key questions:
1) How far is the day-0 extreme from day-1 open? (distance = OTM %)
2) Win rate (day-1 never touches the strike)
3) When it loses, how far past the strike does it go? (max breach)
4) Estimated credit spread P&L at various widths
"""

import os, sys, io
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

if sys.stdout.encoding != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE_CSV = os.path.join(PROJECT_DIR, "output", "R3000", "r3000_all_day1.csv")
OUTPUT_DIR = os.path.join(PROJECT_DIR, "output", "R3000")


def load_data():
    df = pd.read_csv(CACHE_CSV)
    df = df.dropna(subset=["day0_high", "day0_low", "day0_close", "day0_open",
                           "day1_open", "day1_close", "day1_high", "day1_low"])
    df["day0_range"] = df["day0_high"] - df["day0_low"]
    df["day0_close_pct"] = (df["day0_close"] - df["day0_low"]) / df["day0_range"]
    df = df[df["day0_range"] > 0.001].copy()
    print(f"Loaded {len(df):,} events")
    return df


def analyze_call_spreads(df):
    """Sell call spreads at day-0 high after weak long close."""
    longs = df[df["gap_pct"] > 0].copy()
    weak = longs[longs["day0_close_pct"] <= 0.67].copy()

    # Distance: how far is day-0 high from day-1 open (OTM %)
    weak["otm_pct"] = (weak["day0_high"] - weak["day1_open"]) / weak["day1_open"] * 100

    # Breach: did day-1 high exceed day-0 high?
    weak["breached"] = weak["day1_high"] > weak["day0_high"]

    # Breach amount (as % of day-1 open)
    weak["breach_pct"] = np.where(
        weak["breached"],
        (weak["day1_high"] - weak["day0_high"]) / weak["day1_open"] * 100,
        0
    )

    # At expiry (day-1 close): how far past strike?
    weak["close_past_strike"] = np.where(
        weak["day1_close"] > weak["day0_high"],
        (weak["day1_close"] - weak["day0_high"]) / weak["day1_open"] * 100,
        0
    )

    gap_bins = [0, 2, 5, 10, 200]
    gap_labels = ["0-2%", "2-5%", "5-10%", ">10%"]
    weak["gap_bin"] = pd.cut(weak["gap_pct"], bins=gap_bins, labels=gap_labels)

    print(f"\n{'='*110}")
    print("SELL CALL SPREAD AT DAY-0 HIGH (after weak long close)")
    print(f"Short strike = Day-0 High | Weak close = bottom 67% of day range")
    print(f"{'='*110}")
    print(f"\n{'Gap':<8} {'N':>7} {'OTM%':>7} {'Med OTM':>8} {'Win%':>7} | "
          f"{'MnBreach':>9} {'MedBrch':>8} {'P90Brch':>8} | "
          f"{'ClPast%':>8} {'%ClPast':>8}")
    print(f"{'':8} {'':7} {'(mean)':>7} {'':8} {'(noTouch)':>9} | "
          f"{'(ifBrch)':>9} {'(ifBrch)':>8} {'(ifBrch)':>8} | "
          f"{'(mean)':>8} {'(>0)':>8}")
    print(f"{'-'*110}")

    rows = []
    for label in gap_labels:
        g = weak[weak["gap_bin"] == label]
        if len(g) < 10:
            continue
        win_rate = (~g["breached"]).mean() * 100
        breached_only = g[g["breached"]]
        mn_breach = breached_only["breach_pct"].mean() if len(breached_only) > 0 else 0
        med_breach = breached_only["breach_pct"].median() if len(breached_only) > 0 else 0
        p90_breach = breached_only["breach_pct"].quantile(0.90) if len(breached_only) > 0 else 0
        cl_past = g["close_past_strike"].mean()
        pct_cl_past = (g["close_past_strike"] > 0).mean() * 100

        row = {"label": label, "n": len(g), "otm_mean": g["otm_pct"].mean(),
               "otm_median": g["otm_pct"].median(), "win_rate": win_rate,
               "mn_breach": mn_breach, "med_breach": med_breach, "p90_breach": p90_breach,
               "cl_past_mean": cl_past, "pct_cl_past": pct_cl_past}
        rows.append(row)

        print(f"{label:<8} {len(g):>7,} {g['otm_pct'].mean():>7.2f} {g['otm_pct'].median():>8.2f} "
              f"{win_rate:>6.1f}% | {mn_breach:>9.2f} {med_breach:>8.2f} {p90_breach:>8.2f} | "
              f"{cl_past:>8.3f} {pct_cl_past:>7.1f}%")

    # Overall
    win_all = (~weak["breached"]).mean() * 100
    br_all = weak[weak["breached"]]
    cl_past_all = (weak["close_past_strike"] > 0).mean() * 100
    print(f"\n{'ALL':<8} {len(weak):>7,} {weak['otm_pct'].mean():>7.2f} {weak['otm_pct'].median():>8.2f} "
          f"{win_all:>6.1f}% | {br_all['breach_pct'].mean():>9.2f} {br_all['breach_pct'].median():>8.2f} "
          f"{br_all['breach_pct'].quantile(0.90):>8.2f} | "
          f"{weak['close_past_strike'].mean():>8.3f} {cl_past_all:>7.1f}%")

    # Credit spread P&L simulation
    # Assume: sell call spread, short strike at day-0 high, width = W%
    # Credit received ~= some fraction of width (use rough estimates)
    # Max loss = width - credit
    # Win = keep credit; Lose = pay (intrinsic - credit), capped at max loss
    print(f"\n{'='*90}")
    print("ESTIMATED CREDIT SPREAD P&L (short strike at Day-0 High)")
    print(f"{'='*90}")
    print("Assumptions: credit = 30% of spread width (conservative for near-money)")
    print("             P&L based on day-1 close intrinsic value")

    for width_pct in [1.0, 2.0, 3.0, 5.0]:
        credit_pct = width_pct * 0.30  # assume 30% of width as credit

        # For each trade: if day1_close > strike, loss = min(close_past_strike, width) - credit
        # If day1_close <= strike, profit = credit
        pnl = np.where(
            weak["day1_close"] > weak["day0_high"],
            credit_pct - np.minimum(weak["close_past_strike"], width_pct),  # loss scenario
            credit_pct  # win scenario
        )
        mean_pnl = pnl.mean()
        median_pnl = np.median(pnl)
        win_pnl = (pnl > 0).mean() * 100
        sharpe = pnl.mean() / pnl.std() if pnl.std() > 0 else 0
        max_loss = pnl.min()
        avg_loss = pnl[pnl < 0].mean() if (pnl < 0).any() else 0
        avg_win = pnl[pnl > 0].mean() if (pnl > 0).any() else 0

        print(f"\n  Width={width_pct:.0f}%, Credit={credit_pct:.2f}%:")
        print(f"    Mean P&L: {mean_pnl:+.4f}%  Median: {median_pnl:+.4f}%  Win%: {win_pnl:.1f}%")
        print(f"    Avg Win: +{avg_win:.4f}%  Avg Loss: {avg_loss:.4f}%  Max Loss: {max_loss:.4f}%")
        print(f"    Per-trade Sharpe: {sharpe:.3f}")

    return weak, rows


def analyze_put_spreads(df):
    """Sell put spreads at day-0 low after weak short close."""
    shorts = df[df["gap_pct"] < 0].copy()
    weak = shorts[shorts["day0_close_pct"] >= 0.33].copy()

    # Distance: how far is day-0 low from day-1 open (OTM %)
    weak["otm_pct"] = (weak["day1_open"] - weak["day0_low"]) / weak["day1_open"] * 100

    # Breach
    weak["breached"] = weak["day1_low"] < weak["day0_low"]
    weak["breach_pct"] = np.where(
        weak["breached"],
        (weak["day0_low"] - weak["day1_low"]) / weak["day1_open"] * 100,
        0
    )
    weak["close_past_strike"] = np.where(
        weak["day1_close"] < weak["day0_low"],
        (weak["day0_low"] - weak["day1_close"]) / weak["day1_open"] * 100,
        0
    )

    gap_bins = [-200, -10, -5, -2, 0]
    gap_labels = ["<-10%", "-10/-5%", "-5/-2%", "-2/0%"]
    weak["gap_bin"] = pd.cut(weak["gap_pct"], bins=gap_bins, labels=gap_labels)

    print(f"\n\n{'='*110}")
    print("SELL PUT SPREAD AT DAY-0 LOW (after weak short close)")
    print(f"Short strike = Day-0 Low | Weak close = top 67% of day range")
    print(f"{'='*110}")
    print(f"\n{'Gap':<8} {'N':>7} {'OTM%':>7} {'Med OTM':>8} {'Win%':>7} | "
          f"{'MnBreach':>9} {'MedBrch':>8} {'P90Brch':>8} | "
          f"{'ClPast%':>8} {'%ClPast':>8}")
    print(f"{'-'*110}")

    rows = []
    for label in gap_labels:
        g = weak[weak["gap_bin"] == label]
        if len(g) < 10:
            continue
        win_rate = (~g["breached"]).mean() * 100
        breached_only = g[g["breached"]]
        mn_breach = breached_only["breach_pct"].mean() if len(breached_only) > 0 else 0
        med_breach = breached_only["breach_pct"].median() if len(breached_only) > 0 else 0
        p90_breach = breached_only["breach_pct"].quantile(0.90) if len(breached_only) > 0 else 0
        cl_past = g["close_past_strike"].mean()
        pct_cl_past = (g["close_past_strike"] > 0).mean() * 100

        row = {"label": label, "n": len(g), "otm_mean": g["otm_pct"].mean(),
               "otm_median": g["otm_pct"].median(), "win_rate": win_rate,
               "mn_breach": mn_breach, "med_breach": med_breach, "p90_breach": p90_breach,
               "cl_past_mean": cl_past, "pct_cl_past": pct_cl_past}
        rows.append(row)

        print(f"{label:<8} {len(g):>7,} {g['otm_pct'].mean():>7.2f} {g['otm_pct'].median():>8.2f} "
              f"{win_rate:>6.1f}% | {mn_breach:>9.2f} {med_breach:>8.2f} {p90_breach:>8.2f} | "
              f"{cl_past:>8.3f} {pct_cl_past:>7.1f}%")

    win_all = (~weak["breached"]).mean() * 100
    br_all = weak[weak["breached"]]
    cl_past_all = (weak["close_past_strike"] > 0).mean() * 100
    print(f"\n{'ALL':<8} {len(weak):>7,} {weak['otm_pct'].mean():>7.2f} {weak['otm_pct'].median():>8.2f} "
          f"{win_all:>6.1f}% | {br_all['breach_pct'].mean():>9.2f} {br_all['breach_pct'].median():>8.2f} "
          f"{br_all['breach_pct'].quantile(0.90):>8.2f} | "
          f"{weak['close_past_strike'].mean():>8.3f} {cl_past_all:>7.1f}%")

    print(f"\n{'='*90}")
    print("ESTIMATED CREDIT PUT SPREAD P&L (short strike at Day-0 Low)")
    print(f"{'='*90}")

    for width_pct in [1.0, 2.0, 3.0, 5.0]:
        credit_pct = width_pct * 0.30
        pnl = np.where(
            weak["day1_close"] < weak["day0_low"],
            credit_pct - np.minimum(weak["close_past_strike"], width_pct),
            credit_pct
        )
        mean_pnl = pnl.mean()
        median_pnl = np.median(pnl)
        win_pnl = (pnl > 0).mean() * 100
        sharpe = pnl.mean() / pnl.std() if pnl.std() > 0 else 0
        avg_loss = pnl[pnl < 0].mean() if (pnl < 0).any() else 0
        avg_win = pnl[pnl > 0].mean() if (pnl > 0).any() else 0

        print(f"\n  Width={width_pct:.0f}%, Credit={credit_pct:.2f}%:")
        print(f"    Mean P&L: {mean_pnl:+.4f}%  Median: {median_pnl:+.4f}%  Win%: {win_pnl:.1f}%")
        print(f"    Avg Win: +{avg_win:.4f}%  Avg Loss: {avg_loss:.4f}%  Per-trade Sharpe: {sharpe:.3f}")

    return weak, rows


def plot_results(call_weak, call_rows, put_weak, put_rows):
    fig, axes = plt.subplots(3, 2, figsize=(22, 18))
    fig.patch.set_facecolor("#0d1117")

    # Row 1: OTM distance distribution
    for col, (weak, side, color, title) in enumerate([
        (call_weak, "CALLS", "#4ecca3", "Distance to Day-0 High from Day-1 Open (OTM %)"),
        (put_weak, "PUTS", "#ff6b6b", "Distance to Day-0 Low from Day-1 Open (OTM %)"),
    ]):
        ax = axes[0, col]
        ax.set_facecolor("#111827")
        bins = np.arange(-5, 15, 0.25)
        ax.hist(weak["otm_pct"], bins=bins, color=color, alpha=0.7, edgecolor="black", density=True)
        ax.axvline(weak["otm_pct"].mean(), color="yellow", linewidth=2, linestyle="--",
                   label=f"Mean: {weak['otm_pct'].mean():.2f}%")
        ax.axvline(weak["otm_pct"].median(), color="white", linewidth=2, linestyle="--",
                   label=f"Median: {weak['otm_pct'].median():.2f}%")
        ax.axvline(0, color="red", linewidth=1.5, label="ATM")
        ax.set_xlabel("OTM % (distance from day-1 open to strike)", color="white")
        ax.set_ylabel("Density", color="white")
        ax.set_title(f"{side}: {title}", fontsize=12, fontweight="bold", color=color)
        ax.legend(fontsize=9, facecolor="#111827", edgecolor="#333355", labelcolor="white")
        ax.tick_params(colors="white")
        for spine in ax.spines.values():
            spine.set_color("#333355")

    # Row 2: Win rate + breach severity by gap bucket
    for col, (rows, side, colors) in enumerate([
        (call_rows, "CALL SPREAD", ["#1abc9c", "#3498db", "#9b59b6", "#e67e22"]),
        (put_rows, "PUT SPREAD", ["#e74c3c", "#c0392b", "#e67e22", "#f39c12"]),
    ]):
        ax = axes[1, col]
        ax.set_facecolor("#111827")

        labels = [r["label"] for r in rows]
        x = np.arange(len(labels))
        win_rates = [r["win_rate"] for r in rows]
        breach_means = [r["mn_breach"] for r in rows]

        ax2 = ax.twinx()

        bars = ax.bar(x - 0.2, win_rates, 0.35, color=colors, alpha=0.8, edgecolor="black")
        ax2.bar(x + 0.2, breach_means, 0.35, color="#e74c3c", alpha=0.6, edgecolor="black", label="Avg Breach %")

        for i in range(len(labels)):
            ax.text(i - 0.2, win_rates[i] + 1, f"{win_rates[i]:.1f}%", ha="center",
                    fontsize=10, fontweight="bold", color="white")
            ax.text(i + 0.2, 5, f"{breach_means[i]:.2f}%", ha="center",
                    fontsize=9, color="white")

        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=11, color="white")
        ax.set_ylabel("Win Rate % (no touch)", color="#4ecca3", fontsize=11)
        ax2.set_ylabel("Avg Breach % (when breached)", color="#e74c3c", fontsize=11)
        ax.set_ylim(0, 100)
        ax.set_title(f"{side}: Win Rate & Breach Severity by Gap Size",
                     fontsize=12, fontweight="bold", color="white")
        ax.tick_params(colors="white")
        ax2.tick_params(colors="#e74c3c")
        for spine in ax.spines.values():
            spine.set_color("#333355")
        for spine in ax2.spines.values():
            spine.set_color("#333355")

        # Add N labels
        for i, r in enumerate(rows):
            ax.text(i, 3, f"n={r['n']:,}", ha="center", fontsize=8, color="#888888")

    # Row 3: Credit spread P&L by width
    for col, (weak, side, color) in enumerate([
        (call_weak, "CALL SPREADS", "#4ecca3"),
        (put_weak, "PUT SPREADS", "#ff6b6b"),
    ]):
        ax = axes[2, col]
        ax.set_facecolor("#111827")

        widths = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]
        credit_fracs = [0.30]  # conservative

        for cf in credit_fracs:
            mean_pnls = []
            win_pcts = []
            sharpes = []
            for w in widths:
                credit = w * cf
                if side == "CALL SPREADS":
                    pnl = np.where(
                        weak["day1_close"] > weak["day0_high"],
                        credit - np.minimum(weak["close_past_strike"], w),
                        credit
                    )
                else:
                    pnl = np.where(
                        weak["day1_close"] < weak["day0_low"],
                        credit - np.minimum(weak["close_past_strike"], w),
                        credit
                    )
                mean_pnls.append(pnl.mean())
                win_pcts.append((pnl > 0).mean() * 100)
                sharpes.append(pnl.mean() / pnl.std() if pnl.std() > 0 else 0)

            ax.bar(range(len(widths)), mean_pnls,
                   color=[color if m > 0 else "#e74c3c" for m in mean_pnls],
                   alpha=0.8, edgecolor="black")

            for i, (m, w_pct, sh) in enumerate(zip(mean_pnls, win_pcts, sharpes)):
                ax.text(i, m + (0.01 if m >= 0 else -0.03),
                        f"{m:+.3f}%\nW:{w_pct:.0f}%\nSh:{sh:.2f}",
                        ha="center", fontsize=8, color="white",
                        va="bottom" if m >= 0 else "top")

        ax.set_xticks(range(len(widths)))
        ax.set_xticklabels([f"{w:.1f}%" for w in widths], fontsize=9, color="white")
        ax.set_xlabel("Spread Width (%)", color="white")
        ax.set_ylabel("Mean P&L per Trade (%)", color="white")
        ax.set_title(f"{side}: Expected P&L by Spread Width\n(credit = 30% of width)",
                     fontsize=12, fontweight="bold", color=color)
        ax.axhline(0, color="white", linewidth=0.5)
        ax.tick_params(colors="white")
        for spine in ax.spines.values():
            spine.set_color("#333355")

    plt.suptitle("Options Credit Spread Analysis: Sell at Day-0 Extreme After Weak Close",
                 fontsize=18, fontweight="bold", color="white", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    out = os.path.join(OUTPUT_DIR, "options_spread_weak_close.png")
    plt.savefig(out, dpi=150, facecolor=fig.get_facecolor(), edgecolor="none")
    plt.close()
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    df = load_data()
    call_weak, call_rows = analyze_call_spreads(df)
    put_weak, put_rows = analyze_put_spreads(df)
    plot_results(call_weak, call_rows, put_weak, put_rows)
    print("\nDone.")
