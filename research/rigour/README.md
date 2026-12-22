# Trend rules on NIFTY 50 stocks, measured honestly (2011–2025)

Code and results for the paper *Where Does the Gap Go? An Honest Decomposition of
Trend-Following Returns on NIFTY 50 Stocks, 2011–2025* (G. L. Vivek Reddy, December 2026).

**Question.** Eight long/cash trend rules are compared with buy-and-hold:
- SMA crossovers 5/20, 10/30, 20/50 and 50/200;
- absolute momentum over 1, 3, 6 and 12 months.

The usual backtest shortcuts are corrected one at a time:
- same-close fills;
- no costs;
- no interest on cash;
- today's constituents.

The remaining gap is then split into exposure, gross-of-cost timing and costs. Taxes, risk, rebalancing, cost and cash-rate sensitivities, and multiple-testing corrections are also reported.

**Short answer.** No rule beats buy-and-hold under any assumption tested. Relative to buy-and-hold, the shortcuts make the rules look *worse*, not better. The largest identifiable part of the honest gap is the cost of being in cash a third to nearly half of the time. Timing gross of costs is too imprecise to show skill or rule out a modest loss.

## Reproduce

From the repository root, with Python 3.12+:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH=src:.

python -m research.rigour.build_data        # 1. download prices and dividends (Yahoo Finance)
python -m pytest research/rigour/tests -q   # 2. unit tests (statistics, tax model)
python -m research.rigour.validate          # 3. independent re-implementation check
python -m research.rigour.analysis          #    full-sample per-stock checks
python -m research.rigour.survivorship      #    point-in-time universe
python -m research.rigour.run_tax_rf        #    taxes and risk-free rate
python -m research.rigour.turn_of_month     #    overnight gaps around momentum trades
python -m research.rigour.waterfall         # 4. main results (Tables 1-3, 5)
python -m research.rigour.risk              #    Table 4
python -m research.rigour.sensitivity       #    Table 7
python research/rigour/figures.py           #    Figures 1-3
python -m research.rigour.tri_check         #    check against the official NIFTY 50 TRIs (needs the index file, below)
```

Results are written to `research/output/rigour/`. The committed copies there are the outputs behind the paper. The large daily series (`*_series.csv`) are left out; `waterfall.py` regenerates them.

Yahoo Finance revises history, so a fresh download can differ slightly from the data behind the paper. The original databases had these SHA-256 prefixes:

| File | SHA-256 (first 16) |
|---|---|
| `research/data/nifty50_adjusted.db` | `55123f4146064714` |
| `research/data/nifty50_pit_adjusted.db` | `bad9a032149bb984` |
| `research/data/external/dividends.csv` | `cf277fb6eb07c202` |

## Modules

| Module | What it does | Paper |
|---|---|---|
| `core.py` | Data loading and cleaning (44 logged corrections), dated Indian cost schedule, fill logic | §3.1–3.3 |
| `stats.py` | Newey–West HAC, Ledoit–Wolf Sharpe test, stationary bootstrap, White RC, Hansen SPA, Romano–Wolf, DSR, PBO | §3.4 |
| `riskfree.py` | OECD 3-month interbank rate, lagged one month | §3.1 |
| `survivorship.py` | Point-in-time NIFTY 50 membership from 58 index changes | §3.1 |
| `taxes.py` | Indian tax model for one resident individual (gains, dividends, interest) | §3.3, §4.4 |
| `waterfall.py` | Naive-to-honest waterfall, Shapley attribution, exposure/timing/cost split, timing regressions, per-stock tests, sub-periods | §4.1–4.3, §4.6 |
| `risk.py` | Sharpe, volatility, drawdown, Calmar, beta-matched split | §4.2 |
| `sensitivity.py` | Stressed costs and lower cash rates | §4.6 |
| `turn_of_month.py` | Overnight gaps on momentum entry and exit nights | §4.1 |
| `validate.py` | Independent re-implementation of the original engine (narrow scope; see the paper, §3.1) | §3.1 |
| `analysis.py`, `run_tax_rf.py` | Earlier full-sample analyses kept as checks | — |
| `build_data.py` | Downloads the price and dividend data | — |
| `figures.py` | Paper figures | Figs 1–3 |
| `tri_check.py` | Buy-and-hold against the official NIFTY 50 and NIFTY 50 Equal Weight total-return indices | §3.1, Limitations |

## Data and sources

| File | Contents | Source |
|---|---|---|
| `research/data/external/nifty50_changes.csv` | 58 NIFTY 50 changes, 2010–2025, with a source URL per row | NSE Indices press releases (48); news reports (10) |
| `research/data/external/symbol_aliases.csv` | Renamed and merged tickers | NSE and broker symbol-change notices |
| `research/data/external/corporate_actions.csv` | Four demergers missing from the adjusted series | Found in the data; each row notes the event |
| `research/data/external/oecd_ind_ir3tib.csv` | India 3-month interbank rate, monthly | OECD Main Economic Indicators (SDMX API). Source: OECD. |
| `research/nifty50_symbols.txt` | Constituents as of 30 Sep 2025 | Index-fund constituent file, checked against NSE Indices releases |
| `research/data/external/nifty50_tri_monthly.csv` | Month-end NIFTY 50 TRI and NIFTY 50 Equal Weight TRI, Nov 2011–Dec 2025 (columns `index,date,tri`) | niftyindices.com, Reports > Historical Data. **Not redistributed** (NSE Indices terms); download it yourself. |
| Prices and dividends | Daily adjusted OHLC and dividend amounts | Yahoo Finance via `yfinance`. **Not redistributed**; rebuilt by `build_data.py`. |

## Use of AI tools

The code was written with the help of Claude Code (Anthropic). The paper's AI-use statement gives the details.

## Licence

Code: MIT (see `LICENSE` at the repository root). The data files keep their sources' terms: cite the OECD for the interest-rate series and NSE Indices for the index changes.
