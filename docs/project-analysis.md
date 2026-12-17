# Project analysis: novelty, scope, stress test, roadmap

A structured, adversarial review of `paper-trader` against the
**project-architect** protocol (four phases, then a summary). It is written to
find what is wrong, not to sell the project. Where something could not be
verified it says so.

Status date: 2026-10-09. Facts about the project (49 tests, about 1,200 lines
of source across 15 modules, daily bars through yfinance, SQLite storage) come
from the code and the [README](../README.md).

The project's own stated aim is to understand the engineering problems under
trading systems, "rather than the trading itself". It is judged against that
aim here, and also against the question a stranger would ask: *why not use an
existing backtester?*

---

## Phase 1 — Landscape & Novelty Analysis

### 1A. The nearest neighbors

Licence, activity and popularity below are from the GitHub API on 2026-10-09.
Strengths and limitations are general characterisations and should be checked
against each project's current documentation before being relied on.

| Neighbor | What it is | Key strength | Primary limitation |
|---|---|---|---|
| [backtrader](https://github.com/mementum/backtrader) | Event-driven Python backtesting library (GPL-3.0, about 23k stars) | Mature, feature-rich, large user base | Last push on GitHub was 2024-08-19; GPL-3.0 constrains reuse inside other software |
| [vectorbt](https://github.com/polakowo/vectorbt) | Vectorised backtesting and analysis engine | Very fast across many parameter sets; actively pushed (2026-09-26) | Vectorised design is harder to follow bar by bar; GitHub reports its licence as non-standard (`NOASSERTION`), so check before use |
| [zipline-reloaded](https://github.com/stefan-jansen/zipline-reloaded) | Maintained fork of Quantopian's Zipline (Apache-2.0) | Trading calendars and data bundles; a production-shaped pipeline | Heavier to set up and adopt than a small tool; last push 2026-01-06 |
| [backtesting.py](https://github.com/kernc/backtesting.py) | Lightweight Python backtesting library (AGPL-3.0) | Small API, quick to a first result | AGPL-3.0 is a barrier to embedding in anything not itself AGPL |
| [QuantConnect LEAN](https://github.com/QuantConnect/Lean) | Institutional-scale algorithmic trading engine, C# and Python (Apache-2.0, about 22k stars) | Live and backtest on one engine, multi-asset, very active (2026-10-08) | Large platform; far beyond what one person can read end to end |

The space is **crowded and mature**. That is the main fact of this phase.

### 1B. The delta

**What this does that none of the neighbors do, as claimed:**

- It is **small enough to read in one sitting** (about 1,200 lines), so every
  accounting step can be checked by hand. The neighbors optimise for features
  and scale instead.
- It **pins the invisible bugs with tests**: filling at the next bar's open
  (not the signal bar's close), idempotent re-ingestion, validation of bars at
  the boundary, and reconciliation of cash and positions against the fill log.
  Each of these is a failure that "is invisible in the output".
- It reports a **measured finding**, not only a tool: transaction costs at
  Indian discount-broker rates did not change the ranking of parameter sets,
  while at 0.3% commission and 0.2% slippage they did.

**What it does not do that the neighbors do:** multiple symbols, portfolios,
shorting, position sizing, order types, an exchange calendar, or any breadth
of data. On features every neighbor wins outright.

**Novelty rating: Low.** A backtesting engine is a solved, well-served
category. The differentiators are clarity and correctness discipline, which are
qualities of the implementation and not a new capability. The one finding that
could lift this to **Medium** (the cost-sensitivity observation) currently
rests on one stock, one strategy and one two-year window.

**Pivots that could establish novelty:**

1. **Make the cost-sensitivity result a real study.** Turnover-versus-cost
   across many NSE symbols and parameter sets, with the conditions under which
   the ranking flips stated, not merely observed once.
2. **Publish the bug catalogue as the product.** The invisible-failure tests
   (lookahead fill, duplicate bars, upstream NaNs, cost-without-ledger) as a
   small reusable audit that can be run against other engines.
3. **Model Indian equity costs properly.** The current model is a percentage
   commission plus percentage slippage; real Indian costs include statutory
   charges beyond the broker's commission (for example securities transaction
   tax). A correct India-specific cost model is an underserved niche.

---

## Phase 2 — Strategic Positioning & Scope

### 2A. Build vs. contribute matrix

| Option | Rationale | Recommended? |
|---|---|---|
| Fork / extend an existing OSS project | Forking a mature engine would meet the "readable by one person" goal only by deleting most of it; licences (GPL, AGPL) would also bind the result | **No** |
| Contribute upstream to an existing project | A cost-model or calendar contribution is plausible, but the stated aim is learning the underlying problems, which upstream work does not deliver | **Partially**: later, once Pivot 3 yields something worth upstreaming |
| Build a new standalone OSS project | Already done, and it matches the stated aim; not defensible as a competitor to the neighbors | **Yes**, as a learning and demonstration project, not as an alternative tool |
| Build a closed-source / enterprise tool | No coverage, no data licence, one maintainer; nothing a buyer would pay for | **No** |
| Academic research only (no implementation) | The cost finding would need far more data and statistics than exist here | **No, not yet** |

**Recommendation:** keep it standalone, stay explicit that it is a teaching
and verification artifact, and spend further effort on evidence (Pivots 1 and
3), not features. Gap size is small, community maturity of neighbors is high,
and maintenance cost lands on one person.

### 2B. Output scope recommendation

**Blog post + reference implementation.** The repository is the reference
implementation and the README already contains the seed of the post (the
costs section). A paper is not warranted at **Low** novelty with one symbol; a
library is premature because the reusable pieces (the cost model, the
reconciliation check) are not separated from the CLI.

---

## Phase 3 — Relevance & Critical Stress Test

### 3A. Relevance check

- **Why it matters:** backtests routinely overstate results through lookahead
  fills, double-counted data and ignored costs. A small engine that makes
  those specific failures impossible, and tested, speaks to a real and
  common problem.
- **Relevance threshold:** **met narrowly, and only against the project's own
  aim.** As a demonstration of engineering judgment about data pipelines and
  simulated accounting, relevance is high. As a tool, relevance is **weak**:
  anyone who needs a backtester has five mature options, so the project cannot
  be justified by usefulness. To raise relevance, lean on Pivots 1 and 3
  (a defensible finding; India-specific costs) instead of adding features.
- **Verification note:** no external statistic about backtest overfitting or
  cost impact is cited here, since none was verified for this review.

### 3B. The pros

- **The next-open fill rule is pinned by a test.** The README notes the bug it
  prevents is invisible in the output; a mediocre strategy looked good until
  fills moved from the signal bar's close to the next bar's open.
- **Derived state is checked against the ledger.** `Portfolio.reconcile()`
  recomputes cash and positions from the fill log and raises on mismatch, and
  the engine calls it before a report is produced. Commission is recorded on
  the `Fill` itself, and a test fails if cost is charged straight to cash.
- **The test suite needs no network.** CI runs fully offline because fetching
  sits behind a `DataSource` boundary. Failures cannot be caused by a
  rate-limited upstream.
- **The cost result is measured, not assumed.** Costs scale at roughly 0.07
  percentage points per trade, and the ranking changes only at the higher
  rates. The README states the finding that contradicted the author's
  assumption.
- **Scope is honest.** "Paper only", no broker credentials anywhere, and a
  list of what is not done.

### 3C. Harsh criticisms and limitation study

**Technical**

- **One symbol, long-only, all-in or all-out.** `run()` rejects more than one
  symbol, `sell()` raises on shorting, and sizing is "everything affordable".
  That is not a portfolio simulator, and the accounting it proves is the
  easiest accounting there is.
- **Fills ignore liquidity.** Any quantity fills at the open, plus a flat
  percentage slippage. A large order in an illiquid name would not behave
  this way.
- **Raw prices only.** The data source fetches with `auto_adjust=False` and
  stores only Open, High, Low, Close and Volume. Dividends are therefore
  absent from both the strategy and the buy-and-hold baseline, and any
  correction for splits is whatever the provider applied at fetch time. (As I
  understand yfinance's documented behaviour, Yahoo's `Close` is split-adjusted
  but not dividend-adjusted; this was not tested for this review.)

**Theoretical**

- **The headline comparison is a single path.** "24.53% against buy-and-hold's
  4.89%" is one stock over two years. There is no confidence interval, and with
  between 1 and 29 trades per parameter set, a result can be one lucky trade.
- **Parameter sets are ranked on the same data they are judged on.** Picking
  10/30 or 20/50 from that table is in-sample selection. The cost finding
  survives this better than the return finding does, but the README presents
  both without that caveat.
- **"The ranking flips" rests on four parameter sets.** Four points do not
  establish when a ranking flips.

**Practical**

- **No LICENSE file.** The repository is public, but without a licence the
  default is all rights reserved: others may not legally reuse the code.
- **The data source is a scraper-style provider.** yfinance depends on
  Yahoo's unofficial endpoints and terms; its response shape has already
  changed between versions (the README says so).
- **Numbers drift.** Ingestion pulls live data, so a stranger re-running the
  README commands later may get a different table.
- **Another project depends on the printed report.** `investment-intelligence`
  runs this project's CLI as a subprocess and parses its output. The report
  format is now an undeclared API: a cosmetic change here can silently break
  that consumer.

**Competitive**

- **No moat, and no feature advantage.** Every neighbor in Phase 1A exceeds
  this on features, data, and community. The only edge is readability and
  stated reasoning, which is a reputation asset and not a defensible one.

**Limitation study: concrete edge cases and failure modes**

1. **Dividends and corporate actions.** With raw prices and no dividend
   handling, total return is understated for any dividend payer, more so for
   the always-invested baseline. A split or bonus issue after ingestion leaves
   stored history inconsistent until the range is re-ingested.
2. **Holiday gaps.** `missing_weekdays()` reports every weekday without a bar,
   so exchange holidays look like data gaps. It is a "signal to look", not an
   answer, until an exchange calendar exists.
3. **Few-trade results.** The 50/200 set made one trade. A strategy whose
   result is one event cannot be compared with one that made twenty-nine.
4. **Quadratic bar handling.** The engine passes `bars[: i + 1]` to the
   strategy on every step, copying a growing list. It is harmless at two years
   of daily bars and wasteful at decades, or at minute bars.
5. **Report-format coupling** with the consumer described above.

---

## Phase 4 — Structural Breakdown & Execution Roadmap

### 4A. Approach selection

**Bottom-up**, which is how the project was built and which still fits. The
core primitives (idempotent store, next-open engine, reconciled portfolio) are
proven and tested. The remaining risk is **evidence**: whether the cost finding
holds beyond one stock. Resolve that before adding portfolio features. No
deadline was given, so stages are sized relatively.

### 4B. The action map

| Stage | Description | Key deliverable | Effort | Dependencies |
|---|---|---|---|---|
| **1. Data correctness** | Store adjusted close and dividends; add an exchange calendar so holidays stop reading as gaps | Re-ingestable history that matches the provider's adjusted series; a gap report with no false holiday alarms | Days | None |
| **2. Wider evidence** | Run the cost experiment across many NSE symbols and parameter sets; add Sharpe and per-trade statistics | A results table with distributions, not four rows | About a week | Stage 1 (so returns are comparable) |
| **3. Realistic Indian costs** | Add statutory charges to the cost model beside commission and slippage | A cost model whose components are each documented | Days | Stage 2 shows whether costs matter enough to refine |
| **4. Write-up** | Turn the README's costs section into a post, with the reproduction steps pinned to a stored data snapshot | A published post plus a data snapshot that makes the table reproducible | Days | Stages 2 and 3 |

### 4C. Stage-gate questions

1. **Data correctness:** For a symbol with a known dividend in range, does the
   re-ingested series reproduce the provider's adjusted close within 0.5%, and
   does adding dividends change the buy-and-hold return by more than a
   percentage point? If not, the raw-price approach was adequate.
2. **Wider evidence:** Across at least 20 symbols, in what fraction does the
   ranking of parameter sets stay unchanged at discount-broker rates and change
   at 0.3% commission with 0.2% slippage? If the fraction is small, the README
   finding was an artifact of INFY.NS in 2024-25.
3. **Realistic Indian costs:** Does adding statutory charges change the
   ordering at discount-broker rates, or only the absolute return? If only the
   latter, the original conclusion stands and the refinement is cosmetic.
4. **Write-up:** Can someone with no prior access reproduce the cost table
   from the README and the snapshot alone? If not, the post's central number
   cannot be checked and should not be published as a finding.

---

## TL;DR

> - **Novelty: Low.** Backtesting engines are a mature, crowded category; the differentiators are readability and correctness discipline, not a new capability.
> - **Recommended scope:** blog post + reference implementation, centred on the cost-sensitivity finding, not a tool pitched against the established engines.
> - **Top criticism 1 — the headline results are thin:** one stock, one strategy, four parameter sets, between 1 and 29 trades, and in-sample selection.
> - **Top criticism 2 — data and legal gaps:** raw prices with no dividend handling, and a public repository with no LICENSE file.
> - **Approach:** bottom-up. The primitives are proven; gather wider evidence before adding portfolio features.
> - **First next step:** decide on a licence (the owner's choice), then run Stage 2's multi-symbol cost experiment to see whether the finding survives.

---

## Addendum, 2026-12-17: the multi-symbol experiment

Stage 2's experiment has now been run: see [nifty50-study.md](nifty50-study.md).
How it answers the criticisms above:

- **"The headline results are thin."** Partly answered. It now covers 41
  stocks plus the index over 16 years. It is still one strategy family,
  and the universe has survivorship bias.
- **Raw prices.** Answered for the study, which uses adjusted prices
  through `YFinanceSource(adjusted=True)`. The CLI still uses raw prices.
- **In-sample selection.** Unchanged. Four windows were tried, and the
  write-up says so.
- **Quadratic bar handling.** Partly answered. The strategy now reads a
  fixed window, but the engine still slices a growing list.
- **No LICENSE file.** Unchanged; still the owner's decision.

The result moved the project's one finding. The interesting claim is no
longer "costs don't change the ranking". It is that a daily SMA crossover
loses to buy-and-hold on almost every NIFTY 50 stock, and that same-close
fill bias is negligible for it.
