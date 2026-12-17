# NIFTY 50 study: does SMA trend following survive honest execution?

The [project analysis](project-analysis.md) said the cost finding in the
README "rests on one stock, one strategy and one two-year window". This is
the experiment that tests it: the same engine, run on 41 stocks and the
index over 16 years.

Status date: 2026-12-17. Code: [`research/nifty50_study.py`](../research/nifty50_study.py).
Every number below is in [`research/output/`](../research/output/); the
generated summary is [`RESULTS.md`](../research/output/RESULTS.md).

## Questions

1. Before costs, does a moving-average crossover beat simply holding the
   same stock?
2. How much does filling at the signal bar's close (the lookahead mistake
   this project started with) inflate results compared with filling at the
   next open?
3. How much do realistic Indian delivery costs take, and how does that
   scale with turnover?

## Setup

| | |
|---|---|
| Universe | Today's NIFTY 50 constituents (49 parsed from Wikipedia's list "as of 8 December 2025"), keeping the **41** with data from early 2010. Excluded for short history: BSE, COALINDIA, ETERNAL, HDFCLIFE, INDIGO, JIOFIN, MAXHEALTH, SBILIFE |
| Benchmark 2 | The NIFTY 50 price index (`^NSEI`) itself, which has no survivorship bias |
| Period | 2010-01-01 to 2025-12-31, daily bars |
| Prices | Split- and dividend-adjusted (`YFinanceSource(adjusted=True)`); 3 malformed rows dropped at ingestion |
| Strategy | Long-only SMA crossover, all-in/all-out; windows 5/20, 10/30, 20/50, 50/200 |
| Fills | `next_open` (honest default) vs `same_close` (lookahead, for measurement only) |
| Costs per side | free; **realistic** 0.12% + 0.05% slippage; **stressed** 0.25% + 0.10% |
| Metrics | CAGR, annualised volatility, Sharpe (risk-free rate 0), max drawdown, trades per year, exposure |

**Why 0.12%.** Indian equity delivery today costs about 0.12% on the buy
side (STT 0.1%, stamp duty 0.015%, NSE transaction charge about 0.003%,
SEBI fee and GST) and about 0.105% on the sell side, with zero brokerage
at discount brokers. STT on delivery was 0.125% until July 2012. The
stressed case is closer to a full-service broker in the early years. These
are approximations, not a specific broker's schedule.

## Findings (next-open fills, realistic costs, medians across 41 stocks)

**1. Buy-and-hold wins, by a lot.**

| windows | strategy CAGR | buy-and-hold CAGR | stocks beating B&H | max drawdown (B&H −53%) | trades/yr |
|---|---|---|---|---|---|
| 5/20 | 5.8% | 17.2% | 5% | −52% | 15.8 |
| 10/30 | 9.3% | 17.2% | 10% | −44% | 9.3 |
| 20/50 | 7.3% | 17.2% | 5% | −47% | 5.4 |
| 50/200 | 7.7% | 17.2% | 5% | −48% | 1.3 |

The strategy is out of the market about 40% of the time, so it misses a
large share of the long uptrends that drove these stocks. It helps most in
weak or choppy names (ONGC, the Tata Motors series) and hurts most in
steady compounders (Titan, Apollo Hospitals, Eicher Motors).

![Excess CAGR vs buy-and-hold](../research/output/fig1_excess_vs_buy_and_hold.png)

**2. Same-close fills barely matter for this strategy.** The median
inflation from filling at the signal bar's close instead of the next open
is between −0.04 and +0.19 percentage points of CAGR, and about half the
stocks are not inflated at all.

This is not what I expected, given that fixing exactly this bug was the
first thing in the README. The reason is that a crossover on daily closes
carries no consistent information about the next morning's gap. The rule
is still right, and for faster or mean-reversion signals the bias should
be much larger; this result says the bias depends on the signal, not that
it can be ignored.

![Lookahead bias](../research/output/fig2_lookahead_bias.png)

**3. Cost drag is linear in turnover.** At realistic costs it is about 0.19
percentage points of CAGR per trade per year: 2.9 points for 5/20 and 0.26
for 50/200. The ratio stays almost the same across windows, which is also
a useful check that the engine charges costs consistently.

![Cost drag](../research/output/fig3_cost_drag.png)

**4. On the index, a narrow edge disappears after costs.** 20/50 on
`^NSEI` before costs has a Sharpe of 0.75 against 0.71 for holding, with a
smaller worst fall (−32% against −38%). With realistic costs its Sharpe
drops to 0.68. Faster windows are far worse once costs apply (5/20: 1.3%
CAGR against 10.9%).

## What this changes in the README's earlier claim

The two-year INFY result said costs did not change the ranking at
discount-broker rates. Across 41 stocks over 16 years they do: before
costs 5/20 is the second-best window (8.7% median CAGR), and at realistic
costs it is the worst (5.8%), because it trades three times as often as
20/50. But the bigger point is the one the INFY table hid: no window
beats holding the stock.

## Limitations

1. **Survivorship.** The universe is today's index, so every stock in it
   is one that did well enough to be there now. That flatters buy-and-hold
   on single stocks, which is why the index result is reported separately.
2. **Selection.** Four windows were tried and none was chosen in advance,
   so the best of them is optimistic.
3. **Costs and taxes.** Costs approximate Indian delivery charges; capital
   gains tax is ignored, and it would hurt the higher-turnover windows more.
4. **TMPV.** Tata Motors' passenger-vehicle business after the 2025
   demerger. Its earlier history is the old Tata Motors series, so treat
   that row with care.
5. **Data.** Yahoo's adjusted series; not cross-checked against NSE's own
   bhavcopy files.
6. **Risk-free rate 0** in Sharpe. Indian T-bills yielded roughly 4–8% over
   the period, so absolute Sharpe ratios are overstated; comparisons
   between strategies are unaffected.

## Reproducing it

```bash
# once, needs the network (~50 downloads)
PYTHONPATH=src python research/nifty50_study.py ingest

# offline and repeatable, about 7 seconds on 8 cores
PYTHONPATH=src python research/nifty50_study.py run
```

Prices are cached in `research/data/` (ignored by git). Re-ingesting later
can change numbers slightly, because Yahoo revises adjusted history.

## Engine changes this needed

- `engine.run(..., fill_timing="next_open" | "same_close")`. The default is
  unchanged; `same_close` exists only to measure the bias.
- `backtest/metrics.py`: CAGR, volatility, Sharpe, drawdown, exposure,
  with no new dependencies.
- `YFinanceSource(adjusted=True)`. The default is unchanged. Rows that
  fail `Bar` validation are now dropped and counted in `source.rejected`
  instead of aborting the whole fetch. Adjustment rounding occasionally
  puts the open a hair outside high/low.
- `SmaCrossover` reads only the last `slow + 1` closes. The signals are
  identical (there's a test for it), and a 16-year run no longer slows
  down quadratically inside the strategy. The engine still passes a
  growing slice each bar, so limitation 4 in the analysis is only partly
  fixed.
