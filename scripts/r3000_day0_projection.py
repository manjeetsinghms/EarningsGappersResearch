"""
Russell 3000: Can we project Day-0 returns from Gap + EPS Surprise?
====================================================================
1) Multiple regression: day0 = f(gap, eps_surprise)
2) Heatmap: mean day-0 return bucketed by gap x eps_surprise
3) Residual analysis: does EPS surprise explain what the gap doesn't?
4) Out-of-sample R² via cross-validation
"""

import os
import sys
import io
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import PolynomialFeatures

# Fix Windows console encoding
if sys.stdout.encoding != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_CSV = os.path.join(PROJECT_DIR, "data", "russell3000_earnings_10yr.csv")
OUTPUT_DIR = os.path.join(PROJECT_DIR, "output", "R3000")
os.makedirs(OUTPUT_DIR, exist_ok=True)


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
    df = df.dropna(subset=["gap_move_pct", "realized_1d_move_pct", "eps_surprise_pct"])
    df = df[df["eps_surprise_pct"].between(-200, 200)]
    print(f"Clean dataset: {len(df):,} events")
    return df


def regression_analysis(df):
    """Compare models: gap-only, eps-only, gap+eps, gap+eps+interaction."""
    y = df["realized_1d_move_pct"].values
    gap = df["gap_move_pct"].values.reshape(-1, 1)
    eps = df["eps_surprise_pct"].values.reshape(-1, 1)
    gap_eps = np.column_stack([gap, eps])
    gap_eps_inter = np.column_stack([gap, eps, gap * eps])

    models = {
        "Gap only":        gap,
        "EPS only":        eps,
        "Gap + EPS":       gap_eps,
        "Gap + EPS + Interaction": gap_eps_inter,
    }

    print("\n" + "=" * 70)
    print("REGRESSION COMPARISON (5-fold cross-validated R²)")
    print("=" * 70)

    results = {}
    for name, X in models.items():
        lr = LinearRegression()
        lr.fit(X, y)
        r2_train = lr.score(X, y)
        cv_scores = cross_val_score(lr, X, y, cv=5, scoring="r2")
        results[name] = {
            "r2_train": r2_train,
            "r2_cv_mean": cv_scores.mean(),
            "r2_cv_std": cv_scores.std(),
            "model": lr,
        }
        print(f"\n{name}:")
        print(f"  Train R²:  {r2_train:.6f}")
        print(f"  CV R²:     {cv_scores.mean():.6f} +/- {cv_scores.std():.6f}")
        if hasattr(lr, "coef_"):
            coef_names = {
                "Gap only": ["gap"],
                "EPS only": ["eps"],
                "Gap + EPS": ["gap", "eps"],
                "Gap + EPS + Interaction": ["gap", "eps", "gap*eps"],
            }
            for cname, cval in zip(coef_names[name], lr.coef_):
                print(f"  {cname}: {cval:.6f}")
            print(f"  intercept: {lr.intercept_:.6f}")

    # Print incremental R² from adding EPS
    r2_gap = results["Gap only"]["r2_train"]
    r2_both = results["Gap + EPS"]["r2_train"]
    r2_inter = results["Gap + EPS + Interaction"]["r2_train"]
    print(f"\n--- Incremental R² ---")
    print(f"Adding EPS to Gap:          +{(r2_both - r2_gap)*100:.4f}% points")
    print(f"Adding interaction term:    +{(r2_inter - r2_both)*100:.4f}% points")

    return results


def plot_heatmap(df):
    """Heatmap: mean day-0 return by gap bucket x eps surprise bucket."""
    gap_bins = [-100, -10, -5, -3, -1, 0, 1, 3, 5, 10, 100]
    gap_labels = ["<-10", "-10/-5", "-5/-3", "-3/-1", "-1/0",
                  "0/1", "1/3", "3/5", "5/10", ">10"]
    eps_bins = [-200, -20, -10, -5, 0, 5, 10, 20, 200]
    eps_labels = ["<-20", "-20/-10", "-10/-5", "-5/0",
                  "0/5", "5/10", "10/20", ">20"]

    df = df.copy()
    df["gap_bin"] = pd.cut(df["gap_move_pct"], bins=gap_bins, labels=gap_labels)
    df["eps_bin"] = pd.cut(df["eps_surprise_pct"], bins=eps_bins, labels=eps_labels)

    # Mean day-0 return
    pivot_mean = df.pivot_table(values="realized_1d_move_pct",
                                index="eps_bin", columns="gap_bin",
                                aggfunc="mean")
    pivot_count = df.pivot_table(values="realized_1d_move_pct",
                                 index="eps_bin", columns="gap_bin",
                                 aggfunc="count")

    fig, axes = plt.subplots(1, 2, figsize=(20, 8))

    # Mean return heatmap
    ax = axes[0]
    vmax = 8
    im = ax.imshow(pivot_mean.values, cmap="RdYlGn", aspect="auto",
                   vmin=-vmax, vmax=vmax)
    ax.set_xticks(range(len(gap_labels)))
    ax.set_xticklabels(gap_labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(eps_labels)))
    ax.set_yticklabels(eps_labels, fontsize=8)
    ax.set_xlabel("Gap Move (%)")
    ax.set_ylabel("EPS Surprise (%)")
    ax.set_title("Mean Day-0 Return (%) by Gap x EPS Surprise")
    # Annotate cells
    for i in range(pivot_mean.shape[0]):
        for j in range(pivot_mean.shape[1]):
            val = pivot_mean.values[i, j]
            if not np.isnan(val):
                ax.text(j, i, f"{val:.1f}", ha="center", va="center",
                        fontsize=7, fontweight="bold",
                        color="white" if abs(val) > 4 else "black")
    plt.colorbar(im, ax=ax, shrink=0.8, label="Mean Day-0 Return (%)")

    # Count heatmap
    ax = axes[1]
    im2 = ax.imshow(pivot_count.values, cmap="Blues", aspect="auto")
    ax.set_xticks(range(len(gap_labels)))
    ax.set_xticklabels(gap_labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(eps_labels)))
    ax.set_yticklabels(eps_labels, fontsize=8)
    ax.set_xlabel("Gap Move (%)")
    ax.set_ylabel("EPS Surprise (%)")
    ax.set_title("Sample Count by Gap x EPS Surprise")
    for i in range(pivot_count.shape[0]):
        for j in range(pivot_count.shape[1]):
            val = pivot_count.values[i, j]
            if not np.isnan(val):
                ax.text(j, i, f"{int(val):,}", ha="center", va="center",
                        fontsize=6, color="white" if val > pivot_count.max().max()*0.6 else "black")
    plt.colorbar(im2, ax=ax, shrink=0.8, label="Count")

    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, "day0_heatmap_gap_x_eps.png")
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"\nSaved: {out}")


def plot_residual_analysis(df):
    """After regressing day0 on gap, do residuals correlate with EPS surprise?"""
    gap = df["gap_move_pct"].values.reshape(-1, 1)
    y = df["realized_1d_move_pct"].values

    lr = LinearRegression().fit(gap, y)
    residuals = y - lr.predict(gap)

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    # Residuals vs EPS surprise scatter
    ax = axes[0]
    ax.scatter(df["eps_surprise_pct"], residuals, alpha=0.03, s=3, color="navy")
    z = np.polyfit(df["eps_surprise_pct"].values, residuals, 1)
    x_range = np.linspace(-200, 200, 100)
    ax.plot(x_range, np.poly1d(z)(x_range), "r-", linewidth=2,
            label=f"y={z[0]:.4f}x+{z[1]:.4f}")
    corr = np.corrcoef(df["eps_surprise_pct"].values, residuals)[0, 1]
    ax.set_title(f"Residuals vs EPS Surprise (r={corr:.4f})")
    ax.set_xlabel("EPS Surprise (%)")
    ax.set_ylabel("Residual (Day0 - predicted from Gap)")
    ax.axhline(0, color="gray", linewidth=0.5)
    ax.legend(fontsize=9)

    # Binned residual means
    ax = axes[1]
    eps_bins = [-200, -50, -20, -10, -5, 0, 5, 10, 20, 50, 200]
    labels = ["<-50", "-50/-20", "-20/-10", "-10/-5", "-5/0",
              "0/5", "5/10", "10/20", "20/50", ">50"]
    tmp = pd.DataFrame({"eps": df["eps_surprise_pct"].values, "resid": residuals})
    tmp["eps_bin"] = pd.cut(tmp["eps"], bins=eps_bins, labels=labels)
    grouped = tmp.groupby("eps_bin", observed=False)["resid"].agg(["mean", "count", "std"])
    grouped["se"] = grouped["std"] / np.sqrt(grouped["count"])
    colors = ["darkred" if m < 0 else "darkgreen" for m in grouped["mean"]]
    ax.bar(range(len(grouped)), grouped["mean"], yerr=grouped["se"] * 1.96,
           color=colors, alpha=0.7, edgecolor="black", capsize=3)
    ax.set_xticks(range(len(grouped)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Mean Residual (%)")
    ax.set_title("Mean Residual by EPS Surprise Bucket\n(95% CI error bars)")
    ax.axhline(0, color="black", linewidth=0.8)
    for i, (_, row) in enumerate(grouped.iterrows()):
        ax.text(i, row["mean"] + (0.15 if row["mean"] >= 0 else -0.2),
                f'n={int(row["count"]):,}', ha="center", fontsize=6)

    # AM vs PM residual analysis
    ax = axes[2]
    for label, color in [("AM", "darkorange"), ("PM", "purple")]:
        sub = df[df["ampm"] == label]
        sub_gap = sub["gap_move_pct"].values.reshape(-1, 1)
        sub_y = sub["realized_1d_move_pct"].values
        sub_lr = LinearRegression().fit(sub_gap, sub_y)
        sub_resid = sub_y - sub_lr.predict(sub_gap)
        tmp2 = pd.DataFrame({"eps": sub["eps_surprise_pct"].values, "resid": sub_resid})
        tmp2["eps_bin"] = pd.cut(tmp2["eps"], bins=eps_bins, labels=labels)
        grp = tmp2.groupby("eps_bin", observed=False)["resid"].mean()
        offset = -0.15 if label == "AM" else 0.15
        ax.bar([x + offset for x in range(len(grp))], grp.values,
               width=0.3, color=color, alpha=0.7, label=label, edgecolor="black")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Mean Residual (%)")
    ax.set_title("Residual by EPS Surprise: AM vs PM")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.legend()

    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, "day0_residual_vs_eps.png")
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"Saved: {out}")


def plot_prediction_accuracy(df):
    """Predicted vs actual day-0 returns for gap+eps model."""
    gap = df["gap_move_pct"].values
    eps = df["eps_surprise_pct"].values
    y = df["realized_1d_move_pct"].values

    X_both = np.column_stack([gap, eps, gap * eps])
    X_gap = gap.reshape(-1, 1)

    lr_gap = LinearRegression().fit(X_gap, y)
    lr_both = LinearRegression().fit(X_both, y)

    pred_gap = lr_gap.predict(X_gap)
    pred_both = lr_both.predict(X_both)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    for ax, pred, name, r2 in [
        (axes[0], pred_gap, "Gap Only", lr_gap.score(X_gap, y)),
        (axes[1], pred_both, "Gap + EPS + Interaction", lr_both.score(X_both, y)),
    ]:
        ax.scatter(pred, y, alpha=0.03, s=3, color="steelblue")
        lims = [-30, 30]
        ax.plot(lims, lims, "r--", linewidth=1.5, label="Perfect prediction")
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_xlabel("Predicted Day-0 Return (%)")
        ax.set_ylabel("Actual Day-0 Return (%)")
        ax.set_title(f"{name}\nR²={r2:.4f}")
        ax.legend()
        ax.set_aspect("equal")

        # MAE
        mae = np.mean(np.abs(y - pred))
        ax.text(0.05, 0.95, f"MAE: {mae:.2f}%", transform=ax.transAxes,
                fontsize=11, verticalalignment="top",
                bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))

    plt.suptitle("Predicted vs Actual Day-0 Returns", fontsize=14)
    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, "day0_prediction_accuracy.png")
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"Saved: {out}")


if __name__ == "__main__":
    df = load_data()
    results = regression_analysis(df)
    plot_heatmap(df)
    plot_residual_analysis(df)
    plot_prediction_accuracy(df)
    print("\nDone — all projection plots saved to:", OUTPUT_DIR)
