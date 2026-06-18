"""
Deep dive: residuals (day0 - predicted_from_gap) by EPS surprise, AM vs PM.
Are there actionable differences?
"""

import os, sys, io
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

if sys.stdout.encoding != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_CSV = os.path.join(PROJECT_DIR, "data", "russell3000_earnings_10yr.csv")
OUTPUT_DIR = os.path.join(PROJECT_DIR, "output", "R3000")

def load_data():
    df = pd.read_csv(DATA_CSV)
    df["eps_surprise_pct"] = np.where(
        df["consensus_eps"].abs() > 0.001,
        (df["actual_eps"] - df["consensus_eps"]) / df["consensus_eps"].abs() * 100,
        np.nan,
    )
    def classify_ampm(t):
        try:
            return "AM" if int(str(t).split(":")[0]) < 12 else "PM"
        except Exception:
            return np.nan
    df["ampm"] = df["release_time"].apply(classify_ampm)
    df = df.dropna(subset=["gap_move_pct", "realized_1d_move_pct", "eps_surprise_pct", "ampm"])
    df = df[df["eps_surprise_pct"].between(-200, 200)]
    return df

def analyze(df):
    # Fit gap-only model per AM/PM separately (they have different slopes)
    for ampm in ["AM", "PM"]:
        mask = df["ampm"] == ampm
        sub = df[mask]
        lr = LinearRegression().fit(sub[["gap_move_pct"]], sub["realized_1d_move_pct"])
        pred = lr.predict(df.loc[mask, ["gap_move_pct"]])
        df.loc[mask, "predicted_d0"] = pred
        df.loc[mask, "residual"] = df.loc[mask, "realized_1d_move_pct"].values - pred
        print(f"{ampm}: slope={lr.coef_[0]:.4f}, intercept={lr.intercept_:.4f}, n={len(sub):,}")

    eps_bins = [-200, -50, -20, -10, -5, 0, 5, 10, 20, 50, 200]
    labels = ["<-50", "-50/-20", "-20/-10", "-10/-5", "-5/0",
              "0/5", "5/10", "10/20", "20/50", ">50"]
    df["eps_bin"] = pd.cut(df["eps_surprise_pct"], bins=eps_bins, labels=labels)

    # Print detailed table
    print(f"\n{'='*110}")
    print(f"{'EPS Bin':<10} | {'--- AM ---':^45} | {'--- PM ---':^45}")
    print(f"{'':10} | {'N':>6} {'MnRes':>7} {'MdRes':>7} {'Std':>7} {'SE':>6} {'t-stat':>7} | "
          f"{'N':>6} {'MnRes':>7} {'MdRes':>7} {'Std':>7} {'SE':>6} {'t-stat':>7}")
    print(f"{'-'*110}")

    rows = []
    for label in labels:
        r = {"label": label}
        for ampm in ["AM", "PM"]:
            g = df[(df["eps_bin"] == label) & (df["ampm"] == ampm)]["residual"]
            n = len(g)
            mn = g.mean()
            md = g.median()
            sd = g.std()
            se = sd / np.sqrt(n) if n > 0 else np.nan
            t = mn / se if se > 0 else 0
            r[f"{ampm}_n"] = n
            r[f"{ampm}_mean"] = mn
            r[f"{ampm}_median"] = md
            r[f"{ampm}_std"] = sd
            r[f"{ampm}_se"] = se
            r[f"{ampm}_t"] = t
        rows.append(r)
        am, pm = r, r
        print(f"{label:<10} | {r['AM_n']:>6,} {r['AM_mean']:>7.3f} {r['AM_median']:>7.3f} "
              f"{r['AM_std']:>7.2f} {r['AM_se']:>6.3f} {r['AM_t']:>7.2f} | "
              f"{r['PM_n']:>6,} {r['PM_mean']:>7.3f} {r['PM_median']:>7.3f} "
              f"{r['PM_std']:>7.2f} {r['PM_se']:>6.3f} {r['PM_t']:>7.2f}")

    print(f"\nt-stat > 2 = statistically significant at ~95% confidence")
    print(f"Positive residual = day-0 return BETTER than gap predicted")
    print(f"Negative residual = day-0 return WORSE than gap predicted")

    # Difference between AM and PM residuals
    print(f"\n{'='*80}")
    print(f"AM - PM RESIDUAL DIFFERENCE")
    print(f"{'='*80}")
    print(f"{'EPS Bin':<10} {'AM Mean':>8} {'PM Mean':>8} {'Diff':>8} {'Interpretation'}")
    print(f"{'-'*80}")
    for r in rows:
        diff = r["AM_mean"] - r["PM_mean"]
        if abs(diff) < 0.1:
            interp = "No difference"
        elif diff > 0:
            interp = f"AM outperforms PM by {diff:.2f}%"
        else:
            interp = f"PM outperforms AM by {-diff:.2f}%"
        print(f"{r['label']:<10} {r['AM_mean']:>8.3f} {r['PM_mean']:>8.3f} {diff:>8.3f}   {interp}")

    return df, rows


if __name__ == "__main__":
    df = load_data()
    df, rows = analyze(df)
    print("\nDone.")
