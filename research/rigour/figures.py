"""Figures for the paper, drawn only from research/output/rigour/*.csv."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parents[1] / "output" / "rigour"
DEST = Path(sys.argv[1]) if len(sys.argv) > 1 else OUT
S1, S2, S3, S4 = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True})
NICE = lambda r: r.replace("TSMOM", "Abs. mom.")


def fig_waterfall():
    w = pd.read_csv(OUT / "waterfall.csv")
    rules = list(dict.fromkeys(w.rule))[::-1]
    y = np.arange(len(rules))
    naive = w[w.step == 0].set_index("rule").loc[rules]
    hon = w[w.step == 4].set_index("rule").loc[rules]
    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    ax.axvline(0, color=INK2, lw=0.8)
    ax.hlines(y, hon.lo, hon.hi, color=S1, lw=2)
    ax.plot(hon.excess, y, "o", ms=8, color=S1, mec="white", mew=1.5, label="Honest (95% CI)")
    ax.plot(naive.excess, y, "o", ms=8, mfc="white", mec=S2, mew=2, label="Naive")
    ax.set_yticks(y, [NICE(r) for r in rules]); ax.grid(axis="y", visible=False)
    ax.set_xlabel("Rule minus buy-and-hold, CAGR (pp per year)")
    ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.45, 1.14))
    fig.tight_layout(); fig.savefig(DEST / "fig1_naive_vs_honest.pdf"); plt.close(fig)


def fig_decomposition():
    t = pd.read_csv(OUT / "exposure_timing.csv")
    rules = list(t.rule)
    x = np.arange(len(rules))
    parts = [("exposure_part", "Exposure", S1), ("gross_timing", "Timing (gross)", S2), ("costs_part", "Costs", S3)]
    fig, ax = plt.subplots(figsize=(6.4, 3.3))
    pos, neg = np.zeros(len(t)), np.zeros(len(t))
    for col, lab, c in parts:
        v = t[col].to_numpy()
        base = np.where(v >= 0, pos, neg)
        ax.bar(x, v, 0.62, bottom=base, color=c, label=lab, edgecolor="white", linewidth=1.5)
        pos += np.where(v >= 0, v, 0); neg += np.where(v < 0, v, 0)
    ax.plot(x, t.excess_total, "D", ms=6, color=INK, label="Total")
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(x, [NICE(r).rsplit(" ", 1)[0] + "\n" + NICE(r).rsplit(" ", 1)[1] for r in rules], fontsize=8)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("pp per year")
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.13))
    fig.tight_layout(); fig.savefig(DEST / "fig2_decomposition.pdf"); plt.close(fig)


def fig_wealth():
    s = pd.read_csv(OUT / "waterfall_series.csv", index_col=0, parse_dates=True)
    pick = [("Buy-and-hold", INK, "Buy-and-hold"), ("SMA 50/200", S1, "SMA 50/200"),
            ("TSMOM 12m", S2, "Abs. mom. 12m"), ("SMA 5/20", S3, "SMA 5/20")]
    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    ends = []
    for name, c, lab in pick:
        v = np.exp(np.log1p(s[f"{name}|1111"]).cumsum())
        ax.plot(v.index, v, color=c, lw=2 if name != "Buy-and-hold" else 1.6)
        ends.append([v.iloc[-1], lab, c])
    ax.set_yscale("log")
    ax.set_yticks([1, 2, 4, 8]); ax.set_yticklabels(["1", "2", "4", "8"]); ax.minorticks_off()
    ends.sort(key=lambda e: e[0])
    for i in range(1, len(ends)):   # keep end labels apart on the log scale
        ends[i][0] = max(ends[i][0], ends[i - 1][0] * 1.16)
    for yv, lab, c in ends:
        ax.text(s.index[-1] + pd.Timedelta(days=110), yv, lab, color=INK, va="center", fontsize=8)
        ax.plot([s.index[-1] + pd.Timedelta(days=60)], [yv], "s", ms=5, color=c)
    ax.set_xlim(s.index[0], s.index[-1] + pd.Timedelta(days=1100))
    ax.set_xticks([pd.Timestamp(f"{y}-01-01") for y in range(2012, 2027, 2)], [str(y) for y in range(2012, 2027, 2)])
    import matplotlib.dates as mdates; ax.spines["bottom"].set_bounds(mdates.date2num(s.index[0]), mdates.date2num(s.index[-1]))
    ax.set_ylabel("Growth of 1 (log scale)")
    fig.tight_layout(); fig.savefig(DEST / "fig3_wealth.pdf"); plt.close(fig)


if __name__ == "__main__":
    fig_waterfall(); fig_decomposition(); fig_wealth(); print("ok")
