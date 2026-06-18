"""Generate Day 2 follow-through slides: combined all-caps + comparison."""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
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


def draw_stat_cards(fig, cards, card_y, card_h, card_w):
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
                 ha="center", va="center", fontsize=24, fontweight="bold", color=WHITE)
        fig.text(c["x"] + card_w / 2, card_y + 0.018, c["sub"],
                 ha="center", va="center", fontsize=8, color=DIM)


def style_ax(ax):
    ax.tick_params(colors=TEXT, labelsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(GRID)
    ax.grid(axis="y", color=GRID, alpha=0.4, linewidth=0.5)


def draw_bar_chart(ax, labels, rates, counts, colors, title, ylim=50):
    ax.set_facecolor(CARD)
    x = np.arange(len(labels))
    bars = ax.bar(x, rates, 0.5, color=colors, alpha=0.85)
    for i, (bar, rate, n) in enumerate(zip(bars, rates, counts)):
        ax.text(bar.get_x() + bar.get_width() / 2, rate + 1.5,
                f"{rate:.1f}%\n(n={n})", ha="center", fontsize=8,
                color=colors[i], fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9, color=TEXT)
    ax.set_title(title, fontsize=10, color=TEXT, fontweight="bold", pad=8)
    ax.set_ylim(0, ylim)
    ax.set_ylabel("D2 > D1 High %", fontsize=9, color=TEXT)
    style_ax(ax)


# =========================================================================
# SLIDE 1: ALL CAPS COMBINED
# =========================================================================
def draw_slide_all():
    fig = plt.figure(figsize=(20, 11.25), dpi=150)
    fig.patch.set_facecolor(BG)

    fig.text(0.5, 0.96, "Day 2 Follow-Through: All S&P 500 Caps Combined",
             ha="center", va="top", fontsize=22, fontweight="bold", color=WHITE)
    fig.text(0.5, 0.925,
             "Mega/Large: Gap>3% Vol>1.5x  |  Mid/Small: Gap>5% Vol>2x  |  Bullish D1 Close  |  442 Events",
             ha="center", va="top", fontsize=10, color=DIM)

    # Headline cards
    draw_stat_cards(fig, [
        {"x": 0.06, "title": "D2 CLOSE > D1 HIGH", "value": "30.3%",
         "sub": "134 / 442 events", "color": CYAN},
        {"x": 0.37, "title": "D1 HIGH HOLDS AS RESISTANCE", "value": "69.7%",
         "sub": "308 / 442 — D2 close at or below D1 High", "color": GREEN},
        {"x": 0.68, "title": "D2 HIGH BREACHES D1 HIGH", "value": "53.8%",
         "sub": "238 / 442 intraday — but fades back", "color": AMBER},
    ], card_y=0.78, card_h=0.10, card_w=0.28)

    # Bar charts
    ax1 = fig.add_axes([0.06, 0.38, 0.28, 0.32])
    draw_bar_chart(ax1,
                   ["Top 33%", "Mid 33%", "Bot 33%"],
                   [33.1, 24.8, 25.8], [290, 121, 31],
                   [GREEN, AMBER, RED],
                   "1) D1 Close Zone\n% Where D2 Close > D1 High")

    ax2 = fig.add_axes([0.39, 0.38, 0.28, 0.32])
    draw_bar_chart(ax2,
                   ["1.5-2x", "2-3x", "3-5x", "5x+"],
                   [35.7, 30.2, 27.7, 34.4], [42, 159, 177, 64],
                   [GREEN, CYAN, AMBER, GREEN],
                   "2) D1 Volume Multiple\n% Where D2 Close > D1 High")

    ax3 = fig.add_axes([0.72, 0.38, 0.25, 0.32])
    draw_bar_chart(ax3,
                   ["<1.5x", "1.5-2.5x", "2.5-4x", "4x+"],
                   [30.8, 32.3, 28.7, 26.2], [78, 186, 136, 42],
                   [CYAN, GREEN, AMBER, RED],
                   "3) D1 Range / Pre-Earnings ATR(14)\n% Where D2 Close > D1 High")

    # Per-bucket breakdown table
    ax4 = fig.add_axes([0.06, 0.04, 0.42, 0.28])
    ax4.set_facecolor(CARD)
    ax4.axis("off")
    ax4.set_title("Per-Bucket Breakdown: D2 Close > D1 High",
                  fontsize=11, color=TEXT, fontweight="bold", pad=10)

    headers = ["", "Events", "D2>D1H", "Rate", "D2H>D1H", "Vol(med)", "Rng/ATR"]
    col_x = [0.02, 0.15, 0.30, 0.44, 0.58, 0.74, 0.88]

    for ci, h in enumerate(headers):
        ax4.text(col_x[ci], 0.90, h, ha="left" if ci == 0 else "center",
                 va="center", fontsize=9, fontweight="bold", color=CYAN,
                 transform=ax4.transAxes)

    ax4.plot([0.0, 1.0], [0.83, 0.83], color=GRID, linewidth=0.8,
             transform=ax4.transAxes, clip_on=False)

    rows = [
        ("Mega", GREEN, "104", "39", "37.5%", "60.6%", "2.71x", "2.08x"),
        ("Large", CYAN, "170", "49", "28.8%", "51.8%", "2.91x", "2.34x"),
        ("Mid", AMBER, "129", "33", "25.6%", "50.4%", "3.39x", "2.69x"),
        ("Small", RED, "39", "13", "33.3%", "56.4%", "3.35x", "2.67x"),
        ("ALL", WHITE, "442", "134", "30.3%", "53.8%", "3.05x", "2.43x"),
    ]

    for ri, (label, color, events, above, rate, intra, vol, rng) in enumerate(rows):
        y = 0.72 - ri * 0.14
        vals = [label, events, above, rate, intra, vol, rng]
        for ci, v in enumerate(vals):
            if ci == 0:
                ax4.text(col_x[ci], y, v, ha="left", va="center", fontsize=10,
                         fontweight="bold", color=color, transform=ax4.transAxes)
            elif ri == 4:
                ax4.text(col_x[ci], y, v, ha="center", va="center", fontsize=10,
                         fontweight="bold", color=WHITE, transform=ax4.transAxes)
            else:
                ax4.text(col_x[ci], y, v, ha="center", va="center", fontsize=9,
                         color=TEXT, transform=ax4.transAxes)

        if ri == 3:
            ax4.plot([0.0, 1.0], [y - 0.07, y - 0.07], color=GRID, linewidth=1.2,
                     transform=ax4.transAxes, clip_on=False)

    # Key findings
    ins_x = 0.55
    ins_y = 0.04
    ins_w = 0.42
    ins_h = 0.28
    rect_ins = mpatches.FancyBboxPatch(
        (ins_x, ins_y), ins_w, ins_h,
        boxstyle="round,pad=0.01", facecolor=CARD,
        edgecolor=CYAN, linewidth=2, transform=fig.transFigure,
    )
    fig.patches.append(rect_ins)

    fig.text(ins_x + 0.015, ins_y + ins_h - 0.015, "KEY FINDINGS",
             va="top", fontsize=11, fontweight="bold", color=CYAN)

    findings = [
        (GREEN, "Mega caps lead:", "37.5% follow-through, best of all buckets."),
        (AMBER, "Mid caps weakest:", "25.6% — tighter thresholds don't help here."),
        (GREEN, "Close zone still matters:", "Top 33% = 33.1% vs Mid/Bot ~25%."),
        (AMBER, "Volume flat across all:", "No clear predictive signal from vol."),
        (RED, "Range/ATR less dramatic:", "4x+ = 26.2% (vs 10.5% for Mega/Large only)."),
        (RED, "", "Mid/Small actually improve with wider bars (39.1%)."),
        (GREEN, "Intraday breach ~54%:", "D1 high gets tested but holds on close 70%."),
    ]

    for i, (color, label, text) in enumerate(findings):
        y_pos = ins_y + ins_h - 0.042 - i * 0.033
        if label:
            fig.text(ins_x + 0.015, y_pos, label, fontsize=8.5,
                     fontweight="bold", color=color)
            fig.text(ins_x + 0.185, y_pos, text, fontsize=8.5, color=TEXT)
        else:
            fig.text(ins_x + 0.185, y_pos, text, fontsize=8.5, color=TEXT)

    fig.text(0.5, 0.008,
             "Data: yfinance  |  S&P 500  |  Tiered thresholds  |  ATR(14) = 14 pre-earnings trading days",
             ha="center", fontsize=8, color=DIM)

    path = os.path.join(OUT_DIR, "day2_followthrough_slide_all.png")
    fig.savefig(path, dpi=150, facecolor=BG, bbox_inches="tight")
    print(f"Saved: {path}")
    plt.close(fig)


# =========================================================================
# SLIDE 2: COMPARISON — Mega/Large vs Mid/Small
# =========================================================================
def draw_slide_comparison():
    fig = plt.figure(figsize=(20, 11.25), dpi=150)
    fig.patch.set_facecolor(BG)

    fig.text(0.5, 0.96,
             "Day 2 Follow-Through: Mega/Large vs Mid/Small Comparison",
             ha="center", va="top", fontsize=22, fontweight="bold", color=WHITE)
    fig.text(0.5, 0.925,
             "Mega/Large (274 events): Gap>3% Vol>1.5x  |  Mid/Small (168 events): Gap>5% Vol>2x",
             ha="center", va="top", fontsize=10, color=DIM)

    # ---- Headline comparison cards ----
    card_y = 0.79
    card_h = 0.09
    card_w = 0.20

    ml_cards = [
        {"x": 0.06, "title": "MEGA/LARGE", "value": "32.1%",
         "sub": "88/274 D2 close > D1 high", "color": CYAN},
        {"x": 0.28, "title": "MID/SMALL", "value": "27.4%",
         "sub": "46/168 D2 close > D1 high", "color": AMBER},
        {"x": 0.50, "title": "MEGA/LARGE INTRADAY", "value": "55.1%",
         "sub": "151/274 D2 high > D1 high", "color": CYAN},
        {"x": 0.72, "title": "MID/SMALL INTRADAY", "value": "51.8%",
         "sub": "87/168 D2 high > D1 high", "color": AMBER},
    ]
    draw_stat_cards(fig, ml_cards, card_y, card_h, card_w)

    # ---- Close Zone comparison (side by side bars) ----
    ax1 = fig.add_axes([0.06, 0.40, 0.28, 0.30])
    ax1.set_facecolor(CARD)

    zones = ["Top 33%", "Mid 33%", "Bot 33%"]
    ml_rates = [36.5, 24.1, 21.4]
    ml_n = [181, 79, 14]
    ms_rates = [27.5, 26.2, 29.4]
    ms_n = [109, 42, 17]

    x = np.arange(len(zones))
    w = 0.3
    b1 = ax1.bar(x - w / 2, ml_rates, w, color=CYAN, alpha=0.85, label="Mega/Large")
    b2 = ax1.bar(x + w / 2, ms_rates, w, color=AMBER, alpha=0.85, label="Mid/Small")

    for i in range(len(zones)):
        ax1.text(x[i] - w / 2, ml_rates[i] + 1.2,
                 f"{ml_rates[i]:.0f}%\n({ml_n[i]})", ha="center", fontsize=7,
                 color=CYAN, fontweight="bold")
        ax1.text(x[i] + w / 2, ms_rates[i] + 1.2,
                 f"{ms_rates[i]:.0f}%\n({ms_n[i]})", ha="center", fontsize=7,
                 color=AMBER, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(zones, fontsize=9, color=TEXT)
    ax1.set_title("D1 Close Zone\nD2 Close > D1 High %", fontsize=10,
                  color=TEXT, fontweight="bold", pad=8)
    ax1.set_ylim(0, 50)
    ax1.legend(fontsize=8, loc="upper right", facecolor=CARD, edgecolor=GRID, labelcolor=TEXT)
    style_ax(ax1)

    # ---- Volume comparison ----
    ax2 = fig.add_axes([0.39, 0.40, 0.28, 0.30])
    ax2.set_facecolor(CARD)

    # Mega/Large vol buckets (include 1.5-2x)
    vol_labels = ["1.5-2x", "2-3x", "3-5x", "5x+"]
    ml_vol_rates = [35.7, 35.0, 28.6, 29.0]
    ml_vol_n = [42, 103, 98, 31]
    # Mid/Small: no 1.5-2x bucket (threshold is 2x)
    ms_vol_rates = [0, 21.4, 26.6, 39.4]
    ms_vol_n = [0, 56, 79, 33]

    x2 = np.arange(len(vol_labels))
    b1 = ax2.bar(x2 - w / 2, ml_vol_rates, w, color=CYAN, alpha=0.85, label="Mega/Large")
    b2 = ax2.bar(x2 + w / 2, ms_vol_rates, w, color=AMBER, alpha=0.85, label="Mid/Small")

    for i in range(len(vol_labels)):
        if ml_vol_n[i] > 0:
            ax2.text(x2[i] - w / 2, ml_vol_rates[i] + 1.2,
                     f"{ml_vol_rates[i]:.0f}%\n({ml_vol_n[i]})", ha="center",
                     fontsize=7, color=CYAN, fontweight="bold")
        if ms_vol_n[i] > 0:
            ax2.text(x2[i] + w / 2, ms_vol_rates[i] + 1.2,
                     f"{ms_vol_rates[i]:.0f}%\n({ms_vol_n[i]})", ha="center",
                     fontsize=7, color=AMBER, fontweight="bold")

    ax2.set_xticks(x2)
    ax2.set_xticklabels(vol_labels, fontsize=9, color=TEXT)
    ax2.set_title("D1 Volume Multiple\nD2 Close > D1 High %", fontsize=10,
                  color=TEXT, fontweight="bold", pad=8)
    ax2.set_ylim(0, 50)
    ax2.legend(fontsize=8, loc="upper right", facecolor=CARD, edgecolor=GRID, labelcolor=TEXT)
    style_ax(ax2)

    # ---- Range/ATR comparison ----
    ax3 = fig.add_axes([0.72, 0.40, 0.25, 0.30])
    ax3.set_facecolor(CARD)

    atr_labels = ["<1.5x", "1.5-2.5x", "2.5-4x", "4x+"]
    ml_atr_rates = [35.6, 35.0, 30.3, 10.5]
    ml_atr_n = [59, 120, 76, 19]
    ms_atr_rates = [15.8, 27.3, 26.7, 39.1]
    ms_atr_n = [19, 66, 60, 23]

    x3 = np.arange(len(atr_labels))
    b1 = ax3.bar(x3 - w / 2, ml_atr_rates, w, color=CYAN, alpha=0.85, label="Mega/Large")
    b2 = ax3.bar(x3 + w / 2, ms_atr_rates, w, color=AMBER, alpha=0.85, label="Mid/Small")

    for i in range(len(atr_labels)):
        ax3.text(x3[i] - w / 2, ml_atr_rates[i] + 1.2,
                 f"{ml_atr_rates[i]:.0f}%\n({ml_atr_n[i]})", ha="center",
                 fontsize=7, color=CYAN, fontweight="bold")
        ax3.text(x3[i] + w / 2, ms_atr_rates[i] + 1.2,
                 f"{ms_atr_rates[i]:.0f}%\n({ms_atr_n[i]})", ha="center",
                 fontsize=7, color=AMBER, fontweight="bold")

    ax3.set_xticks(x3)
    ax3.set_xticklabels(atr_labels, fontsize=9, color=TEXT)
    ax3.set_title("D1 Range / ATR(14)\nD2 Close > D1 High %", fontsize=10,
                  color=TEXT, fontweight="bold", pad=8)
    ax3.set_ylim(0, 50)
    ax3.legend(fontsize=8, loc="upper left", facecolor=CARD, edgecolor=GRID, labelcolor=TEXT)
    style_ax(ax3)

    # ---- Bottom left: Per-bucket table ----
    ax4 = fig.add_axes([0.06, 0.04, 0.42, 0.30])
    ax4.set_facecolor(CARD)
    ax4.axis("off")
    ax4.set_title("Per-Bucket Detail", fontsize=11, color=TEXT, fontweight="bold", pad=10)

    headers = ["Bucket", "Events", "D2>D1H", "Intraday", "Vol(mean)", "Rng/ATR"]
    hcol = [0.02, 0.18, 0.34, 0.50, 0.68, 0.86]

    for ci, h in enumerate(headers):
        ax4.text(hcol[ci], 0.90, h, ha="left" if ci == 0 else "center",
                 va="center", fontsize=9, fontweight="bold", color=CYAN,
                 transform=ax4.transAxes)

    ax4.plot([0.0, 1.0], [0.83, 0.83], color=GRID, linewidth=0.8,
             transform=ax4.transAxes, clip_on=False)

    tbl = [
        ("Mega", GREEN, "104", "37.5%", "60.6%", "3.40x", "2.08x"),
        ("Large", CYAN, "170", "28.8%", "51.8%", "3.14x", "2.34x"),
        ("Mid", AMBER, "129", "25.6%", "50.4%", "3.83x", "2.69x"),
        ("Small", RED, "39", "33.3%", "56.4%", "3.84x", "2.67x"),
    ]

    for ri, (label, color, ev, rate, intra, vol, rng) in enumerate(tbl):
        y = 0.70 - ri * 0.16
        vals = [label, ev, rate, intra, vol, rng]
        for ci, v in enumerate(vals):
            c = color if ci == 0 else TEXT
            w2 = "bold" if ci == 0 else "normal"
            ax4.text(hcol[ci], y, v, ha="left" if ci == 0 else "center",
                     va="center", fontsize=10, fontweight=w2, color=c,
                     transform=ax4.transAxes)

        if ri == 1:
            ax4.plot([0.0, 1.0], [y - 0.08, y - 0.08], color=GRID, linewidth=0.5,
                     linestyle="--", transform=ax4.transAxes, clip_on=False)

    # ---- Bottom right: Key differences ----
    ins_x = 0.55
    ins_y = 0.04
    ins_w = 0.42
    ins_h = 0.30
    rect_ins = mpatches.FancyBboxPatch(
        (ins_x, ins_y), ins_w, ins_h,
        boxstyle="round,pad=0.01", facecolor=CARD,
        edgecolor=GREEN, linewidth=2, transform=fig.transFigure,
    )
    fig.patches.append(rect_ins)

    fig.text(ins_x + 0.015, ins_y + ins_h - 0.015,
             "KEY DIFFERENCES: MEGA/LARGE vs MID/SMALL",
             va="top", fontsize=11, fontweight="bold", color=GREEN)

    diffs = [
        (CYAN, "Overall:", "Mega/Large 32.1% vs Mid/Small 27.4% follow-through."),
        (GREEN, "Close Zone:", "Strong close helps Mega/Large (+15pp top vs bot)"),
        (AMBER, "", "but Mid/Small are flat across zones (~27% regardless)."),
        (RED, "Range/ATR INVERTED:", "Mega/Large: tight bars better (36% vs 11%)"),
        (GREEN, "", "Mid/Small: WIDE bars better (39% vs 16%). Opposite pattern!"),
        (CYAN, "Volume:", "Mega/Large: lower vol slightly better (36% vs 29%)."),
        (AMBER, "", "Mid/Small: HIGHER vol better (39% at 5x+ vs 21% at 2-3x)."),
        (WHITE, "Implication:", "Mega caps follow through on orderly strength."),
        (WHITE, "", "Mid/Small caps follow through on explosive momentum."),
    ]

    for i, (color, label, text) in enumerate(diffs):
        y_pos = ins_y + ins_h - 0.042 - i * 0.029
        if label:
            fig.text(ins_x + 0.015, y_pos, label, fontsize=8.5,
                     fontweight="bold", color=color)
            fig.text(ins_x + 0.185, y_pos, text, fontsize=8.5, color=TEXT)
        else:
            fig.text(ins_x + 0.185, y_pos, text, fontsize=8.5, color=TEXT)

    fig.text(0.5, 0.008,
             "Data: yfinance  |  S&P 500  |  Tiered thresholds by market cap  |  ATR(14) = 14 pre-earnings trading days",
             ha="center", fontsize=8, color=DIM)

    path = os.path.join(OUT_DIR, "day2_followthrough_comparison.png")
    fig.savefig(path, dpi=150, facecolor=BG, bbox_inches="tight")
    print(f"Saved: {path}")
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    draw_slide_all()
    draw_slide_comparison()
    print("Done.")
