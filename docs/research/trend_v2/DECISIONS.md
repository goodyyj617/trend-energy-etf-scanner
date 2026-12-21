# Trend Strategy v2 Decisions

## Settled decisions

All decisions in this section have status `Accepted`.

1. Existing collector implementation and activation work is paused.
2. PR #18 and PR #24 remain as baseline preregistration records and are not deleted.
3. The existing v1 cohort will not be activated during Trend Strategy v2 research.
4. The existing scanner Boolean is considered too entangled to serve as the canonical v2 architecture.
5. The trend-energy score, score-breakout trigger, and score-lookback grid are retired from the primary Trend v2 research path.
6. R20 and ER20 threshold grids will not be retained as independent v2 grids.
7. Fixed holding-period exits are prohibited in v2.
8. Complete Cartesian parameter search is prohibited.
9. SPY-relative portfolio return and downside risk are primary research objectives.
10. Codex must use repository context files instead of relying on long chat history.
11. The primary deliverable is a reusable web backtest and strategy-comparison tool, not a one-off preferred strategy result.
12. The user must be able to configure signals and backtest rules from the web UI.
13. Strategy execution results and evaluation criteria must be separate so unchanged backtests can be re-evaluated without rerunning.
14. The default comparison method is non-compensatory: configurable gates, Pareto selection, epsilon tolerance, robustness vetoes, and lexicographic tie-breaking.
15. The UI may provide user-adjustable metric weights only as a separately labeled exploratory comparison mode; weighted rankings must not override mandatory gates or the default Pareto/robustness result.
16. The visible web interface is Korean-first.
17. Every acronym and metric must have a dedicated explanation with formulas, variable definitions, numerical examples, interpretation, assumptions, and limitations.
18. Strategy runs, evaluation profiles, and evaluation runs must be versioned, hashed, and preserved in history to expose threshold or weight changes made after observing results.

### Research lab decisions (2026-10-08)

19. Build a new single-screen research lab (`lab/`, Streamlit) instead of extending the Foundation UI. The Foundation code is preserved but no longer the primary product path.
20. Portfolio-level metrics compared with SPY on the same dates are primary. Trade-level metrics (t-statistic of mean trade return, Profit Factor, win rate, median trade return) are shown as secondary evidence of a per-trade statistical edge.
21. Supersedes the Cartesian-product prohibition in decision 8 for the lab: a two-dimensional parameter grid (normally one signal parameter x one exit parameter, at most 12 values per axis) is allowed for robustness analysis. Unrestricted multi-dimensional search remains prohibited.
22. Strategy blocks start from price and volume with minimal derived indicators (moving average, prior N-day high/low, average volume), one numeric parameter per block. Finer refinement comes later.
23. ETFs first; individual stocks are allowed through the yfinance path, with an explicit survivorship-bias warning.
24. Lab robustness uses no weighted score: pass/fail gates, neighbor survival, connected passing regions, leave-one-year-out re-checks, then lexicographic ordering (region size, neighbor survival, LOYO pass share, Calmar).
25. Default lab gates come from CHARTER.md: CAGR >= 0.80 x SPY CAGR, |MDD| <= 0.75 x |SPY MDD|, at least 30 completed trades. Gates are not lowered automatically when no candidate passes.

### Research lab test bench (2026-10-09)

26. Uninvested cash earns a T-bill return by default: BIL total return, and before BIL existed (2007-05) the 13-week T-bill rate (^IRX) / 252. A 0% option remains for comparison.
27. ETF universes go through a recorded filter funnel: cash-like ETFs (Morningstar "Ultrashort Bond" / money market) are never traded and serve only as the cash proxy; default asset classes exclude bonds; AUM >= $1B; expense ratio <= 0.75%; near-duplicates (daily-return correlation >= 0.98, computed only on pre-holdout data) keep the larger fund. Metadata is fetched once into `lab/etf_meta.csv` and is current-day data (survivorship bias acknowledged).
28. A holdout period (default start 2024-01-01) is excluded from all research runs. Only saved strategies can be evaluated on it, unchanged; every evaluation and every change to the holdout setting is logged.
29. Every distinct strategy evaluated (single runs, grid cells, checklist variants) is logged; the count and the spread of their Sharpe ratios feed the Deflated Sharpe Ratio.
30. Every backtest is shown next to three baselines on the same dates, costs and cash: SPY buy-and-hold, SPY 200-day moving-average timing, and an equal-weight daily-rebalanced universe.
31. Single-strategy robustness is a 7-item pass/fail checklist with no weights: gates, neighbor parameters (> 50% of +/-1-step variants pass), 2x cost, LOYO, both halves, Calmar above SPY 200-day timing, DSR >= 0.95.
32. Strategy blocks may be fixed rules with no numeric parameter (moving-average stack, up candle); such blocks are excluded from grids.

### Strategy-family comparison (2026-10-09)

33. Pre-registered family menu `family-menu-v1`, fixed before any results were seen:
    entries breakout N {20, 30, 50, 80, 120, 200}, above_ma N {50, 80, 100, 150, 200, 250},
    momentum N {21, 42, 63, 126, 189, 252}; exits low_break N {10, 15, 20, 30, 50, 80},
    below_ma N {20, 30, 50, 100, 150, 200}, atr_trail k {1.5, 2, 2.5, 3, 4, 5}.
    Values cover short/medium/long horizons with roughly geometric spacing. Changing the menu after
    seeing results is a new pre-registration (new version), not an edit.
34. Families are compared by whole-grid behaviour, ordered lexicographically by Gate pass share,
    largest connected passing region, share of cells with Calmar above SPY 200-day timing, then
    median Calmar. Lower-quartile Calmar, median CAGR/MDD and median trade count are shown but do
    not order. Every cell is logged as a trial.

### Confirmation-condition test (2026-10-09)

35. A family is refined by adding ONE entry block at a time at that block's default value
    (no tuning of the added parameter), rerunning the family's 6x6 grid. A variant is an
    improvement only if it is a Pareto improvement on the four family ordering metrics.
36. An added condition is adopted only if it is an improvement on every universe tested
    (here: ETF snapshot 2017-2023 and long-history multi-asset 2000-2023), and only if the
    improvement is material (simpler rules preferred, CHARTER principle 8).
    Finalists for refinement are the families with the lowest sum of family-comparison ranks
    across universes. Results: `docs/research/lab/2026-10-09_family_comparison_and_refinement.md`.
37. New block: market trend (SPY close > SPY N-day SMA), a regime filter for new entries.

### Holdout, criteria review, sizing (2026-10-10)

38. F1 (120d breakout + 126d momentum / 80d low exit, equal sizing, long-history universe)
    was evaluated once on the holdout (2024-01-02 - 2026-10-08) under the unchanged criteria and
    failed (return 0.71 x SPY, drawdown 0.82 x SPY). F1 is not adopted.
39. The return gate (CAGR >= 0.80 x SPY CAGR) is retained by user decision.
40. Checklist "halves" v2: in each half of the research period, strategy Calmar >= SPY Calmar.
    v1 (full gate in each half) passed 0 of 49 gate-passing cells and re-imposed the
    full-period return requirement on bull-only halves.
41. DSR uses the effective number of trials N_eff = rho + (1 - rho) * N, where rho is the mean
    pairwise correlation of the trials' monthly returns (pairs with >= 24 overlapping months).
    Monthly trial returns are stored in lab_results/trial_returns.pkl. Threshold 0.95 unchanged.
42. The holdout verdict uses the return and drawdown gates only; the trade count of a short
    holdout is shown as reliability information.
43. Inverse-volatility sizing (target = equity / K x min(median vol / own vol, 2), 60-day vol)
    met its pre-declared adoption rule (Pareto improvement for >= 5 of 9 families in both
    universes: 7 and 6) and is the app's default sizing; equal sizing remains selectable.
    Record: docs/research/lab/2026-10-10_holdout_criteria_sizing.md.

### Legacy operations (2026-10-10)

44. The v1 Backtest Only workflow no longer runs on a schedule; it is manual-only
    (workflow_dispatch). v1 is frozen and no longer on the research path, each run took 3-5 hours,
    and runs that overlapped a merge to main correctly refused to publish (failed 2026-10-09 and
    2026-10-10). The published v1 outputs in docs/data stay as they are. The OOS manifest
    records the PR #18 baseline blob of the workflow as history; the OOS collector was never
    activated, so no cohort is affected. Daily ETF Scan is unchanged.

### Wider family menu and common add-on test (2026-10-10, registered before running)

The research goal is breadth: test many filters, entries and exits and judge which kinds work.
Components are judged by whole-grid behaviour and consistency across universes; the DSR stays
the bar for a final single strategy only.

45. Pre-registered menu `family-menu-v2`, fixed before any v2 result was seen. v1 values unchanged, plus
    entries ma_cross N {40, 60, 100, 150, 200, 250}, bollinger k {1.0, 1.25, 1.5, 2.0, 2.5, 3.0},
    rsi_min X {50, 55, 60, 65, 70, 75}, williams X {-50, -40, -30, -20, -10, -5}; exit trailing_pct
    X {5, 8, 10, 15, 20, 30}. 7 entries x 4 exits = 28 families, 36 cells each. Ordering as in 34;
    families are ranked across universes by the sum of their ranks.
46. New block ma_cross: SMA(round(N/4)) > SMA(N). The short window is fixed at a quarter of the long
    one (50/200 is the classic golden cross) to keep one parameter per block.
47. Common add-on test: one block at its default value is added to every family (a family built
    on that same block is skipped) and each family's grid is compared with the plain family by the
    Pareto verdict of 35. A component is "generally helpful" when it improves a majority of the
    tested families in every universe, "generally harmful" when it worsens a majority in every
    universe, otherwise inconclusive. First component tested: initial stop (stop_loss_pct 10%),
    the open "initial-stop families" question. Universes and settings: those of 43 (inverse-vol
    sizing, ETF snapshot 2017-2023 and long-history multi-asset 2000-2023).
48. Results of 45 and 47: momentum x trailing_pct has the lowest rank sum (1 + 2); the
    trailing_pct exit family ranks first on average in both universes and below_ma last. The 10%
    initial stop is inconclusive (improves 18/28 families on the long history, worsens 19/28 on the
    snapshot) and is not added by default. Trials 6,393, N_eff ~1,402.
    Record: docs/research/lab/2026-10-10_family_menu_v2.md.

### Macro regime filters (2026-10-19, registered before running)

Question: do market-regime and macro indicators improve trade timing beyond the price-only
rules? Each indicator is tested as a component across every family, as in 47, not tuned.

49. Macro data are FRED daily series that are market observations and are not revised later:
    T10Y3M (10-year minus 3-month Treasury), BAA10Y (Moody's Baa corporate minus 10-year
    Treasury), VIXCLS (VIX close). A decision on day t uses only values dated on or before the
    previous trading day (publication lag); a value older than 10 calendar days counts as missing,
    and a missing value means "condition false" (no buy for a filter, no sale for an exit).
    Research runs read the frozen file lab/macro_snapshot.csv.gz. Revised or monthly series
    (NFCI, unemployment, PMI, GDP) are excluded: FRED serves only the latest vintage, so a
    backtest would see revisions that were not known at the time.
50. New regime blocks, one parameter each, defaults fixed now: curve_ok T10Y3M > 0 (curve not
    inverted); credit_calm BAA10Y <= its 200-observation SMA (spread not above trend);
    vix_calm VIX < 25. Together with the existing market_trend (SPY > 200-day SMA) these are
    the four regimes. Each has an exact complement exit (market_off, curve_inverted,
    credit_stress, vix_high) that sells every holding when the regime turns off.
51. Test: for each of the four regimes, two forms, each as the common add-on test of 47 on the
    universes and settings of 43 (8 tests x 2 universes): (a) entry filter only (blocks new
    buys); (b) regime switch = the filter plus its complement exit (moves to cash). Verdicts per
    form follow 47: generally helpful / generally harmful / inconclusive. A macro indicator is
    said to add timing value only if one of its forms is generally helpful; whether it beats the
    price-only market_trend in the same form is reported by comparing their improve counts and
    is descriptive. A descriptive table of SPY next-day returns and 63-day forward returns in
    each regime state is shown for context and decides nothing. Thresholds and windows are not
    tuned in this round; any later tuning is a new registration. Every cell is logged as a trial.
52. Results of 51 (improve / mixed / worse of 28 families, snapshot | long): no macro indicator adds
    timing value. Yield curve and VIX are generally harmful in both forms (curve filter 6/1/21 |
    0/5/23, VIX filter 0/0/28 | 6/4/18). Credit spread is inconclusive with opposite directions
    (filter 6/0/22 | 17/11/0), the same pattern as the price-only market_trend filter (3/1/24 |
    19/7/2). The market_trend switch is the most consistent but still inconclusive (17/5/6 |
    8/20/0, no family worse on the long history). Nothing is added by default. Trials 22,521,
    N_eff ~7,049. Record: docs/research/lab/2026-10-19_macro_regime_filters.md.
53. Daily alert (operations, not research): lab/daily_alert.py, run by the Daily Alert workflow
    after each US close, reports the four regimes and the orders queued by the model portfolio
    of config/alert.yml for the next open, as a comment on a GitHub issue (Telegram optional). It
    reports signals only, no performance, so the holdout period stays unseen for research.

### Confirmation filters as common add-ons (2026-10-22, registered before running)

54. Question: do the volume and trend-confirmation filters generally help the 28 families? Three
    entry blocks are tested, each at its existing default and not tuned, as the common add-on test
    of 47 on the universes and settings of 43: volume_surge (volume > 1.5 x prior 20-day average),
    obv_up (OBV > its 10-day SMA), ma_stack (SMA20 > SMA60 > SMA120 > SMA200, no parameter).
    The fourth filter proposed with them, market_trend (SPY > 200-day SMA), was already tested in
    51-52 and is not rerun. Verdicts follow 47. A filter that is generally helpful is still not
    added by default without a separate decision. Every cell is logged as a trial.
55. Results of 54 (improve / mixed / worse of 28 families, snapshot | long): no filter is generally
    helpful; all three are inconclusive. volume_surge 7/2/19 | 15/9/4 and ma_stack 4/5/19 | 21/7/0
    point in opposite directions, the same pattern as the market_trend filter in 52; obv_up is the
    least harmful (16/8/4 | 12/10/6) but misses a majority on the long history and its median
    Calmar change is near zero. Nothing is added by default. Trials 28,569, N_eff ~8,662.
    Record: docs/research/lab/2026-10-22_confirmation_filters.md.

### Market-trend switch on the top family (2026-10-22, registered before running)

56. Candidate: the top v2 family momentum x trailing_pct with the market_trend switch of 51
    (entry filter market_trend 200 + exit market_off 200, both at their defaults), settings and
    universes of 43. In each universe the family's 6x6 grid is run with the switch and the cell
    ranked first by the grid ordering (largest region, neighbor survival, LOYO, Calmar among
    Gate-passing cells) is chosen; if no cell passes, that is the result for that universe. The
    chosen cell is run through the 7-item checklist of 31 (halves v2 of 40, DSR with N_eff of 41)
    in its own universe. Descriptive only, deciding nothing: the same cell without the switch, and
    each universe's chosen cell run on the other universe. The holdout is not used. A cell that
    passes all 7 items is reported as a holdout candidate for the user to decide on; nothing is
    adopted by this test.
57. Results of 56: snapshot 2017-2023 has no Gate-passing cell (all 36 fail the return gate,
    median CAGR 0.42 x SPY), so no candidate. Long 2000-2023: 7 of 36 pass; the top cell
    momentum 189 / trailing 10% passes 3 of 7 checklist items (gate, halves, beats SPY 200-day)
    and fails neighbors (3/8), 2x cost, LOYO (0.67) and DSR (0.26). The switch cuts the drawdown
    (-34% to -24%) but also the return, leaving the cell on the edge of the return gate. Not a
    holdout candidate; C2 (6/7) remains the strongest. Trials 28,581, N_eff ~8,665.
    Record: docs/research/lab/2026-10-22_market_switch_checklist.md.

### Exploration gate and family menu v3 (2026-10-22, registered before running)

58. Two gates, both fixed now. Exploration gate (for comparing families and components):
    strategy Calmar >= 1.0 x SPY Calmar on the same dates, |MDD| <= 0.75 x |SPY MDD|, completed
    trades >= 30; no return gate, so strategies that earn less than SPY but lose much less
    survive. LOYO under this gate re-checks the Calmar and drawdown conditions. Final gate
    (unchanged, 39): CAGR >= 0.80 x SPY, |MDD| <= 0.75 x |SPY MDD|, trades >= 30. A holdout
    candidate must pass the final gate and the 7-item checklist of 31 evaluated under the final
    gate; the final gate is not changed after these results are seen. Results show both gates.
59. Pre-registered menu `family-menu-v3`: v2 unchanged plus new price/volume blocks, one parameter
    each, other windows fixed. Entries: near_high (close >= (1 - X%) x 252-day highest close)
    X {2, 5, 8, 12, 16, 20}; adx_trend (Wilder ADX(14) >= X and +DI > -DI) X {15, 20, 25, 30, 35, 40};
    keltner (close > EMA20 + k x ATR14) k {0.5, 1.0, 1.5, 2.0, 2.5, 3.0}; cmf_min (Chaikin Money
    Flow 20 >= X) X {-0.05, 0, 0.05, 0.10, 0.15, 0.20}. Exits: momentum_neg (N-day return < 0)
    N {21, 42, 63, 126, 189, 252}; rsi_below (RSI14 < X) X {30, 35, 40, 45, 50, 55}; cmf_below
    (CMF20 < X) X {-0.25, -0.20, -0.15, -0.10, -0.05, 0}. 11 entries x 7 exits = 77 families.
60. Test: the 77-family comparison under the exploration gate, on the universes and settings of
    43. Families are ordered as in 34 and ranked across universes by rank sum. Descriptive:
    average family rank of each entry and each exit block per universe (as in 48), and each
    family's final-gate pass share. For the three families with the lowest rank sum, the top cell
    of each universe's grid (ordering of 34 under the exploration gate) is run through the
    checklist under both gates. A cell passing all 7 items under the final gate is reported as a
    holdout candidate for the user to decide on; nothing is adopted by this test.
61. Results of 60 (exploration gate): breakout x atr_trail has the lowest rank sum (1 + 6), then
    breakout x below_ma (9 + 1) and breakout x rsi_below (8 + 3). breakout is the best entry in
    both universes and trailing_pct the best exit, as in 48. Among new blocks keltner is the best
    entry (mid-upper in both), near_high and adx_trend are mid, cmf_min is near the bottom; the
    three new exits are all in the lower half. No checklist cell passes 7/7 under the final
    gate; the best is breakout 80 / below_ma 200 on the long history (5/7), below C2 (6/7). Under
    the exploration gate breakout 20 / rsi_below 50 on the snapshot passes 6/7 (fails only DSR,
    0.50). No holdout candidate. Trials 32,139, N_eff ~9,572.
    Record: docs/research/lab/2026-10-22_menu_v3_exploration_gate.md.

### Absolute drawdown limit (2026-10-22, user decision, registered before running)

62. By user decision, both gates add an absolute limit |MDD| <= 15% on the research period
    (grid.EXPLORE_GATES and grid.FINAL_GATES; LOYO re-checks it with each year removed). The
    relative limit 0.75 x |SPY MDD| and the other conditions of 58 are unchanged. This makes both
    gates stricter, not looser, and is the user's stated goal rather than a reaction to which
    families passed. The test of 60 is rerun unchanged on menu v3 under the new gates.
    The fixed-rule blocks ma_stack and up_candle were never part of the family runs (their base
    configuration has no entries); ma_stack was only tested as a common add-on in 54.
63. Results of 62 (menu v3 under the 15% drawdown limit): exploration-gate passing cells fall to
    45 (snapshot) and 62 (long) of 2,772; final-gate passing cells to 0 and 3. bollinger entries
    take the seven lowest rank sums, and every top cell is bollinger k = 3.0, the largest menu
    value (rarely invested). Their checklists pass at most 6/7 under the exploration gate (all
    fail DSR, 0.41-0.58) and at most 2/7 under the final gate. Descriptive: a daily-rebalanced
    SPY/T-bill mix scaled to a 15% drawdown returns 6.6% (snapshot, 41% SPY) and 3.3% (long, 25%
    SPY); the top cells beat it on Calmar but not on snapshot CAGR. No holdout candidate.
    Trials 32,161, N_eff ~9,586. Proposals for period bias (rolling windows, universe/period
    split, CPCV/PBO, block bootstrap) and multi-variable search (Sobol sampling with PBO) are in
    docs/research/lab/2026-10-22_drawdown_limit_and_next_methods.md; none is adopted yet.

### Goal-based criterion, rolling windows, universe/period split (2026-10-22, registered before running)

The user's goal is the highest return with the smallest drawdown, without relying on leverage.

64. Goal criterion (lab/target.py). Each strategy is blended daily with T-bills at the largest
    weight w in [0, 1] (0.01 steps) that keeps its research-period |MDD| <= 15%; w = 1 when the
    drawdown is already within 15% (no leverage). The same scaling of SPY gives the reference
    "SPY + T-bill mix". A cell passes when its scaled CAGR >= the mix's scaled CAGR and it has
    >= 30 completed trades. This replaces the gates of 58 and 62 for exploration; those gates
    stay defined and are still reported.
65. Time robustness: rolling windows of three full calendar years stepping one year inside each
    research period; in each window the strategy and the mix keep their full-period weights,
    and the window counts as won when the strategy's CAGR >= the mix's. window_share = share of
    windows won. Universe/period split: a third sample, the long-history universe on the
    snapshot dates (2017-08-01 - 2023-12-31), so that "same ETFs, different period" and "same
    period, different ETFs" can be told apart.
    Test: menu v3 (77 families) in the three samples. Family order (lexicographic): share of
    passing cells, largest connected passing region, median window_share, median excess CAGR
    over the mix; families ranked across samples by rank sum. The top cell of a family is the
    passing cell ordered by region size, neighbor survival, window_share, excess CAGR. Reported
    for the three families with the lowest rank sum, with DSR. Holdout-candidate rules are
    registered after the multi-variable search (Sobol + PBO), not here; nothing is adopted.
66. Multi-variable search (lab/explore.py), by user decision replacing "no exhaustive search
    beyond two parameters" with a fixed-budget sample: 2,048 points of an unscrambled Sobol
    sequence over 8 variables, the same points in the three samples of 65, settings otherwise of
    43. Variables: entry block (the 11 menu-v3 entries) and its value inside its menu range,
    snapped to the parameter step; exit block (the 7 menu-v3 exits) and its value likewise;
    filter (none, market_trend, ma_stack, obv_up, volume_surge, adx_trend, near_high at their
    defaults); initial stop (none for half the points, otherwise 5-20%); max positions 5-20;
    sizing equal or inverse-vol. Every point is evaluated with 64 and 65 and logged as a trial.
    Reported: share of passing points; per-variable summaries (descriptive); PBO by CSCV with 12
    contiguous blocks of monthly returns, ranking by min(CAGR, 0.15 x Calmar) in each half; and
    the robust point = passing in all three samples with window_share >= 0.5 in each, maximizing
    the smallest excess over the mix across samples, with its DSR. A point is proposed as a
    holdout candidate only if it passes in all three samples, has window_share >= 2/3 in each,
    and PBO < 0.5 in every sample; the user decides whether to evaluate it, and the holdout
    verdict would use the criterion of 64.

### Strategy-only test (2026-10-22, user decision, registered before running)

67. By user decision the primary test is now the rule itself, without portfolio construction
    (replacing "portfolio metrics are primary" for exploration). lab/single.py: every ETF is
    traded alone, 100% in while a position is open and in T-bills otherwise (one engine run with
    one slot per symbol and entries not limited by cash; each symbol's trades equal a stand-alone
    run, checked by a test). Costs, price and liquidity filters as in 43; max positions and
    sizing play no role. A symbol is judged if it has >= 3 years of data in the period. Symbol
    excess = 15%-budget CAGR of the strategy (64) - 15%-budget CAGR of that symbol's buy-and-hold.
    The sleeve portfolio, built from the trade records, is the daily equal-weight average of the
    stand-alone accounts; it is evaluated with 64 (against the SPY + T-bill mix) and 65. A cell
    passes when >= 50% of judged symbols have excess >= 0 and the sleeve passes 64. Family order:
    share of passing cells, largest connected passing region, median symbol pass share, median
    sleeve excess; ranked across the three samples of 65 by rank sum, menu v3. The portfolio-level
    run of 65 is kept as a comparison. Every cell is logged as a trial (sleeve curve).
68. The Sobol search of 66 is run in the strategy-only mode: the same 2,048 points, variables 1-6
    (max positions and sizing are dropped as portfolio settings). Pass, PBO (on sleeve monthly
    returns), robust point and holdout-candidate rule as in 66, with the pass of 67 and the
    sleeve's window_share.
69. Results of 65, 67 and 68. Portfolio level (65): passing cells 48 / 888 / 105 (snapshot / long /
    long 2017-2023); best families beat the 15%-budget SPY+T-bill mix by 0.2-1.9 points a year,
    DSR 0.16-0.54. Strategy-only (67): passing cells 0 / 220 / 28; no family beats buy-and-hold
    (same budget) on a majority of snapshot ETFs; trailing_pct families lead on the long history,
    and the same ETFs on 2017-2023 mostly fail, so the split points to the period, not the
    universe. Sobol (68): pass 0% / 10.7% / 0.2%, no point passes all three samples; PBO 0.68 /
    0.25 / 0.53. No holdout candidate. Trials 41,049, N_eff ~11,956.
    Record: docs/research/lab/2026-10-22_strategy_only_and_sobol.md.

### Individual stocks from CRSP, point-in-time universe (2026-10-23, registered before running)

The user wants the test on individual stocks, with a universe wide enough not to be a
large-cap proxy of SPY, and the goal stated as "CAGR above SPY with MDD below SPY" without
leverage. The user's CRSP daily stock file (1991-2024, delisted stocks included) is used
locally or from the user's Google Drive in Colab; the data is never committed.

70. Data and universe (lab/crsp.py). Common stocks (SHRCD 10, 11) on NYSE, AMEX and Nasdaq.
    Prices are total-return adjusted (chain of 1 + RET anchored at the last split-adjusted
    price, like yfinance Adj Close); volume x CFACPR keeps close x volume the day's dollar
    volume. Point-in-time universe: at each year-end the TOP_N = 1,000 stocks by market value
    (|PRC| x SHROUT) are the entry candidates of the following year (Panel.eligible); a
    holding that drops out is kept until its exit rule fires. Delisting: one bar on the next
    trading day at last close x (1 + DLRET), DLRET missing -> -30% for codes 500 and 520-584
    (Shumway 1997), else 0; the engine's forced "delist" exit sells at that bar
    (Panel.delist_exit). A stock's last two bars are never entry candidates. Price >= $5 and
    20-day dollar volume >= $5M filters of 43 still apply; 10 bp per side. Research samples:
    1993-02-01 - 2023-12-31 (SPY's history) and 2017-08-01 - 2023-12-31; 2024 stays unseen.
    Top 3,000 is a later registration if the top 1,000 shows anything.
71. Test (lab/crsp_study.py, strategy-only mode of 67). Menu v3 families and 1,024 Sobol
    points over variables 1-6 of 66, in both samples. A cell passes when its sleeve portfolio
    (equal weight over that day's eligible and held stand-alone accounts, 100% invested, no
    leverage) has CAGR >= SPY CAGR, |MDD| <= |SPY MDD| and >= 30 completed trades. Family
    order: pass share, largest connected passing region, median CAGR excess over SPY, median
    share of stocks beating their own buy-and-hold at the 15% budget (67); ranked across the
    two samples by rank sum. PBO by CSCV (12 blocks) on the Sobol sleeves per sample. The
    15%-budget metrics of 64-65 are reported alongside. A point or cell is proposed as a
    holdout candidate only if it passes in both samples with window_share >= 2/3 in each and
    PBO < 0.5 in both; the user decides on the holdout look (verdict: the goal of this item).
    Every cell is logged as a trial. Results and the record go into a dated note under
    docs/research/lab/ when the run finishes.

### Per-position risk management layer (2026-10-23, components registered before any run)

The user wants strategies built on the risk management of individual positions, not on asset
allocation. Review: docs/research/lab/2026-10-23_quant_models_small_account.md.

72. Engine components, all off by default (existing configs keep their keys and results, checked
    by tests): exit block atr_stop (close < entry - k x ATR14 of the signal day; k default 2,
    range 0.5-5); sizing "risk" (shares = risk_pct% of equity / initial stop distance, risk_pct
    default 1, with an optional cap max_weight on one position; a symbol without an initial
    stop is not bought); heat (no buy that lifts the sum of open initial risks above this
    fraction of equity); breakeven_r (after a gain of X R the stop moves to the entry price,
    exit reason "손익분기 이동"). Pyramiding (adding units as a position gains) is not built yet.
    Time stops and fixed or partial profit targets stay excluded by the CHARTER unless the user
    changes it. Trade-level R-multiple statistics (expectancy, win rate, SQN) are the secondary
    readout of this layer.
    Test (to run after 71): base rules = the families that pass 71 in both samples or, if none,
    breakout x trailing_pct and momentum x trailing_pct (the two-sample leaders of 48 and 61).
    On the CRSP universe of 70, account level, no leverage, max_positions 20: a Sobol sample of
    1,024 points over atr_stop k {0.5-5}, risk_pct {0.25-2}, max_weight {5-25%}, heat {2-20%
    or off}, breakeven_r {off, 0.5-2}, trailing exit value within its menu range, entry value
    within its menu range; verdict as in 71 (CAGR >= SPY, |MDD| <= |SPY MDD|, both samples,
    window_share, PBO), plus after-cost and after-tax CAGR (round trip 0.5% unless the user
    gives the broker's terms; Korean capital-gains tax 22% above 2.5M won a year).
73. CHARTER amendment by user decision (2026-10-23): two risk-management exits are allowed.
    time_stop N (exit when a position has been held N trading days and its close is at or below
    the entry price; profitable positions are not touched; default 20, range 5-120) and
    take_profit_pct X (on the first close at or above entry x (1 + X%), sell 50% at the next open,
    once; the rest follows the other exits; default 20, range 5-100). An unconditional holding
    period and a target that closes the whole position stay prohibited. A position with a partial
    sale is one row in the trade list, its return combining both sales (exit reason suffixed
    "(부분 익절 50% 후)"); the sales are in BacktestResult.partial_exits and lab/single.py rebuilds
    the part-stock, part-cash stand-alone account from them (tested against the one-slot engine).
    Both join the variables of the risk-management test of 72.
74. Long runs on the CRSP panel: the first Colab run stopped after 4 families when a worker ran
    out of memory (block outputs and exit arrays of every family stayed in the cache). The study
    now frees rule-specific arrays when the family changes (SignalCache.drop_rule_data), stores
    the next-exit array as int32, and computes the per-symbol metrics as matrices
    (target.fit_weights; identical weights, per-symbol buy-and-hold now from float64 prices,
    differences < 1e-6). Results of the four finished families stand; the run resumes from them.
    A second stop (8 workers on 51 GB, after 15 more families) came from memory peaks of
    workers coinciding: the notebook now allows about 8 GB per worker, and the runner restarts
    the pool with one worker fewer and resumes when a worker is killed. Finished families are
    unaffected (each is written only when complete).
75. The daily alert of 53 drops the model portfolio and its next-open orders: the user does not
    need them, and no strategy has passed the final gate (the alert strategy was only the v2
    leader's defaults). It now reports the four regimes of 50 with, for each: the current value,
    the on rule, how long the current state has held, a plain-language reading (level band,
    one-month change, percentile since 1990, distance to the 200-day reference), a flag on the
    day a regime flips, and a fixed explanation of what the indicator measures. The research
    verdict of 52 (no regime improved timing; macro adds nothing beyond SPY's 200-day line) is
    repeated in every comment so the alert is read as context, not as a trading signal.
    Bug fixed with it: yfinance stamps the current day's bar at an intraday time (tz-aware,
    differing per ticker), so the wide pivot put it in a separate row that was NaN for SPY and
    most holdings while a few tickers' signals still fired. lab/data.normalize_dates maps every
    stamp to the New York trading date; the alert additionally drops trailing rows with no SPY
    close (daily_alert.trim_incomplete_tail). Research results are unaffected: the snapshot
    files are midnight-stamped, and a yfinance cache file could carry such a stamp only on its
    last row (the download day), which lies after every research end date (holdout start - 1).

76. Results of 71, families part (CRSP point-in-time top 1,000, strategy-only, menu v3, 5,544
    cells): no cell meets the goal in either sample (0 / 2,772 each). Nearly every cell has a
    smaller drawdown than SPY (best CAGR among them 8.8% vs SPY 9.9% on 1993-2023, 10.4% vs 12.7%
    on 2017-2023). At the 15% drawdown budget 19.7% of 1993-2023 cells beat the SPY + T-bill mix
    (best +2.2 points), none on 2017-2023. The rule beats holding the stock on only 15-34% of
    stocks (family medians). trailing_pct exits and long entry windows lead both samples. The
    Sobol part of 71 was not run (Colab TPU quota). Trials 46,593 (Colab log merged), N_eff
    ~13,459. Record: docs/research/lab/2026-10-24_crsp_individual_stocks.md.

### Daily alert redesign (2026-10-24, user request)

### Selection, then trading (2026-10-24, user direction, registered before running)

The user's direction after 76: first screen out stocks that must not be bought, then pick stocks
and entry timing with swappable filters, widen the universe to small caps, keep the existing exits,
and run on the lab computer via Google Drive. Review: docs/research/lab/2026-10-24_selection_then_trade_design.md.

77. Screens (lab/screens.py), all price/volume/size/dividend based (CRSP has no accounting data;
    Compustat can be added later). Exclusion screens (True = do not buy): x_downtrend (12-1 return
    < X%), x_drawdown (close < 52w high x (1 - X%)), x_volatility (60d vol in top X%), x_lottery
    (max daily return over 21d >= X%), x_overextended (36m return in top X%), x_small (cap < $X M),
    x_thin (21d dollar volume < $X M). Selection scores (higher = better, combined by mean
    percentile rank, top K stay buyable): s_momentum (M-1 return), s_high52, s_smooth (share of up
    days over M months), s_quality (M-1 return / M-month vol), s_volume_trend, s_small, s_large,
    s_dividend (M-month dividend yield), s_reversal (-M-month return), s_lowvol. Screens are
    decided on each month's last trading day and hold for the next month (Panel.eligible); the
    engine buys eligible symbols in selection-rank order (Panel.rank). Universe: CRSP top 3,000 by
    year-end market value (as 70 with TOP_N = 3,000), price >= $5, 21-day dollar volume >= $1M.
    Stage A test (lab/screen_study.py): every exclusion screen (and none) x every selection score,
    grid = exclusion value {4 registered values} x K {20, 50, 100, 200}, two entry variants
    (always, above_ma 100), fixed trading layer: trailing_pct 30 + atr_stop 3 (risk unit), sizing
    risk 1% / position cap 10%, max 20 positions, 20 bp per side; samples of 71; account level.
    Verdict per cell: CAGR >= SPY and |MDD| <= |SPY MDD| and >= 30 trades. Family order: pass
    share, largest connected passing region, median CAGR excess, median window share; rank sum
    across samples. Reported alongside: 15%-budget metrics, buyable count. Stage B (entries,
    exits, risk layer by Sobol around the best screens) is registered after Stage A. Every cell
    is a trial. Runs on the lab computer through scripts/crsp_remote.py (panel copied from Drive
    to a temporary folder, results written back, folder deleted).
78. Results of 77, Stage A (CRSP top 3,000, 4,640 cells, lab computer): 94 / 2,320 cells pass on
    1993-2023 and 106 / 2,320 on 2017-2023, but only 2 cells pass both samples and neither sits in
    a region that passes in both. The selection score decides; exclusion screens move pass shares
    only within 2-6%. Winners flip between samples: dividend yield (18.1% vs 0.4%), small caps
    (6.5% vs 0.4%), 36-month reversal (6.0% vs 0%) on 1993-2023; large caps (4.3% vs 40.1%) on
    2017-2023. Momentum selection passes no cell in either sample under the fixed trading layer.
    No holdout candidate. Trials 51,233 (lab-computer log merged), N_eff ~16,515.
    Record: docs/research/lab/2026-10-25_screen_comparison_top3000.md.
79. Representative-filter comparison of the selection scores (screens v2, registered before any
    run). Every selection score of lab/screens.py (42, tiers 1-3, each at its registered default
    lookback; exact values are left to later robustness tests) is tested alone: hygiene defaults
    always on (history 12 m, price >= $5, dollar volume >= $1M, Amihud bottom 20% out; no size
    floor), exclusion {none, Minervini trend template 25} x top K {20, 50, 100} = a 2 x 3 grid per
    score. Two entries (always, above_ma 100) x two trading layers: hold (trailing_pct 30 +
    atr_stop 3) and replace (new exit block left_list: sold the day after the stock leaves the
    monthly list, + atr_stop 3). Sizing risk 1% / cap 10%, max 20 positions, 20 bp per side,
    samples of 71, CRSP top 3,000, account level. Verdict and family order as 77 (pass share,
    largest region, median CAGR excess, median window share); scores ranked by rank sum across
    samples per (entry, layer), with tier averages. 2,016 cells, every cell a trial. Runner:
    lab/score_study.py through scripts/crsp_remote.py (study "scores"; a Drive panel without SIC
    codes is rebuilt). Entry-timing filters are redesigned after this result.
    Design: docs/research/lab/2026-10-25_screens_v2_design.md.
80. Stage B: blends of the consistent top selection scores x a Sobol sample of the trading layer
    (user approved 2026-10-26, registered before any run). Selection: every 2- and 3-combination
    of {dollar volume, trend efficiency, large cap, smoothness, accumulation/distribution, OBV
    slope} (15 + 20), each at its default lookback, combined by the mean percentile rank, plus
    12-1 momentum alone (36). Trading layer: the same 32 Sobol points (lab.explore.sobol, 7
    variables) for every combination and both samples: exclusion {hygiene, + tt_fail 25}, top K
    {20, 50, 100}, layer {hold (trailing_pct 15-40), replace (left_list, no trailing)}, atr_stop
    {off, 2, 3, 4}, risk_pct 0.5-2.0, max_positions {10, 15, 20, 30}. Fixed: entry always, cap
    10%, 20 bp per side, hygiene defaults (no size floor), no leverage. Risk sizing needs an
    initial stop; a point without an ATR stop would buy nothing, so it is sized with equal slots
    (1 / max positions) and its risk % is unused. 36 x 32 x 2 = 2,304 runs, every run a trial.
    Pass as 79 (CAGR >= SPY, |MDD| <= |SPY MDD|, >= 30 trades); dd_excess and window share kept.
    Judging: per combination, pass share of the 32 points then median CAGR excess per sample;
    rank = sum of the two sample ranks; a combination passing in one sample only is never
    promoted. For the top combinations, where the both-sample passes sit in layer space (no
    single-point regions). PBO (CSCV) over all runs is information only; DSR only for 1-3
    finalists if such a region exists. No holdout. Runner: lab/combo_study.py through
    scripts/crsp_remote.py (study "combos"); it writes the memo figures itself.
    Design: docs/research/lab/2026-10-26_stage_b_design.md.
    Result (2026-10-26, run 19:51-22:18 KST): 197 / 203 of 1,152 runs pass (1993-2023 /
    2017-2023); 34 of 36 combinations have a both-sample pass, 73 both-sample (combination,
    point) passes, 67 of them in the hold layer. Top by rank sum: efficiency + large (pass share
    53% / 56%, median excess +0.4 / +0.5 pp), dollar volume + efficiency + large (50% / 50%).
    Replace layer passes 1-7% at every ATR setting; momentum alone never passes (the replace
    layer without an ATR stop does not revive it). Rank correlation of combinations across
    samples 0.30; PBO 30% / 60%; DSR of three representative points 0.85-0.97 (1993-2023) and
    0.57-0.74 (2017-2023) at N 635-17,000. Read as index-like (large, liquid names), not a
    selection edge. No holdout candidate. Trials +2,304 (lab-computer log on Drive, not merged).
    Record: docs/research/lab/2026-10-26_stage_b_results.md.
81. Stage C: entry strategies x exit strategies on a daily universe (user requests 2026-10-26,
    registered before any run). Universe: each trading day the top 3,000 common stocks by the
    21-session average market value up to that day (lab.crsp --daily; the engine reads the mask
    on the signal day and buys at the next open), delisted names included with the forced
    delisting exit; panel = every name ever in that set. Hygiene screens evaluated daily (12-month
    history >= 90%, price >= $5, 21-day dollar volume >= $1M, Amihud top 20% out); no size floor,
    no trend template, no month-end list. Entries (E1-E9 fire only on the first day the condition
    is true; canonical value in brackets): E0 always (control); E1 close > prior N-day high, N
    20/[55]/100; E2 SMA(fast) crosses above SMA200, fast 20/[50]/100; E3 close > prior 252-day
    high and volume >= m x prior 50-day average, m 1.2/[1.5]/2.0; E4 yesterday's Bollinger(20, 2)
    bandwidth in the lowest p% of 126 days and close > upper band, p 10/[20]/30; E5 close > SMA200
    and RSI(2) < r, r 5/[10]/15; E6 MACD crosses above signal with MACD > 0, (8,17,9)/[(12,26,9)]/
    (19,39,9); E7 +DI(14) crosses above -DI(14) with ADX(14) >= a, a 15/[20]/25; E8 L-month
    return > T-bill return over the same span, L 3/6/[12]; E9 open >= prior high x (1 + g),
    volume >= 3 x prior 50-day average, close > open, g 2/[4]/6%. Exits (full sale at the next
    open; delisting exit common; no extra common stop): X1 close < peak close x (1 - x), x
    15/[25]/35%; X2 chandelier close < peak close - k x ATR(22), k 2/[3]/4 (new path exit; the
    existing atr_trail uses ATR(14)); X3 close < prior N-day low, N 10/[20]/50; X4 close < SMA(N),
    N 20/[50]/100; X5 N-day return < 0, N 21/[63]/126; X6 Parabolic SAR (step a, max 0.2) flips
    above the price, a 0.01/[0.02]/0.03 (fires on the flip day; a position bought in a downtrend
    waits for the next flip); X7 close > SMA5 or RSI(2) > r, r 60/[70]/80; X8 SPY < SPY SMA(N),
    N 100/150/[200]; X9 stop at entry - k x ATR(14) of the signal day, breakeven after +2R, time
    stop after 60 sessions if close <= entry, k 1.5/[2]/3. 3 x 3 cells per pair (E0: 3), 756
    cells per sample, samples as 71. C1 every signal (lab/single.py, trade lists kept); C2 a
    20-slot account, 1/20 of equity at purchase, no rebalancing, signals while full dropped,
    priority (a) 20-day dollar volume on every cell, and on each pair's canonical cell also (b)
    mean percentile of trend efficiency (6 months) and market value among that day's eligible
    names and (c) random (seed 81). Cost 20 bp per side, T-bill cash, no leverage. Gate as 79
    (C2: CAGR > SPY, |MDD| < |SPY MDD|, >= 30 trades). Per-signal table (E1-E9): every signal
    traded on its own with the same exits, bought at the next open, overlapping signals of one
    symbol allowed, cost included (engine run_backtest(outcomes=True), reusing first_exit); per
    cell: signals, expectancy, win rate, payoff, average holding days, share of big winners
    (return >= +50%). Missed vs taken: C2(a) trades matched to that table by (symbol, signal day);
    counts, per-signal expectancy and big-winner share of taken vs missed, signal-day
    market-value rank quartiles. (Matching to C1 trades was dropped after the dry run: C1 holds
    one position per symbol and ignores signals while held, so most account buys had no C1 twin.) Judging: entry rank = median
    over every exit x cell, exit rank likewise, per sample; pass share and neighbours within 3 x
    3; Spearman of ranks across samples; entries below E0 flagged; index check (beta, down
    capture, excess by period) on the top pairs; PBO information only; DSR only for 1-3
    finalists; holdout unused; nothing changed after results. Runs 1,512 C1 + 1,512 C2 + 360
    priority (all 90 pairs incl. E0), each a trial. Runner lab/stage_c_study.py through
    scripts/crsp_remote.py --study stagec (panel lab_crsp/panel_daily3000, results
    lab_crsp/stagec_daily3000). Design: docs/research/lab/2026-10-26_stage_c_design.md.
    Result (2026-10-27, run 00:21-05:11 KST; workers cut 6 -> 5 -> 4 for memory, one pair
    recomputed after a checkpoint file was emptied by a sync): C2 passes 17 / 22 of 756 cells
    (1993-2023 / 2017-2023); median C2 CAGR 2.9% / 3.2% with MDD -79% / -43% against SPY 9.9% /
    -55%, 12.7% / -34%. No pair has a connected (>= 2 cells) passing region in both samples, so
    no finalist and no DSR. Exit ranks agree across samples (Spearman 0.97: X1 % trailing and X9
    stop bundle top, X7 bounce exit and X8 market exit bottom); entry ranks do not (0.20; E5
    pullback first in both). Best pair E5 x X1: 5-cell region in 1993-2023, 1 cell in 2017-2023,
    excess mostly from 1999-2003. C1: about 1% net expectancy per signal, win rate about 40%,
    payoff about 2. C2 bought mostly 1-4% of the signals, the larger names (signal-day cap rank
    median 170-670 vs 1,000-1,500 missed), and the missed signals had the higher per-signal
    return for every entry. Priority (b) and (c) beat dollar volume on 58-59 of 90 pairs in
    1993-2023, 32-40 in 2017-2023. PBO C2 6% / 52%, C1 26% / 72%. No holdout candidate.
    Trials +3,024 (lab-computer log on Drive, not merged). Record:
    docs/research/lab/2026-10-27_stage_c_results.md.
82. Stage D: capture the signals the 20-slot account missed (user request 2026-10-27, accepting
    more risk; registered before any run). Only the choice of signals changes; universe, hygiene,
    entries E1-E9, exits X1-X9 (3 x 3 cells), 20 slots of 1/20 of equity, no rebalancing, held
    names skipped, signals while full dropped, T-bill cash are as 81. Variants: band of the
    signal-day market-value rank {1-3,000 (Stage C), 501-3,000, 1,001-3,000} (signals outside
    are not candidates) x priority when signals exceed the free slots {20-day dollar volume
    (Stage C), smallest first, random seed 81}; every variant at 20 and 40 bp per side. Accounts
    are replayed from the regenerated per-signal tables (lab_crsp/stagec_signals_v2, with exit
    signal day and cancelled signals) by lab/signal_replay.py (equal to the engine, PR #91). The
    'all x dollar volume x 20 bp' variant must first reproduce Stage C's saved C2 equity within
    1e-5 relative, else the run stops. Gate as 81 (CAGR > SPY, |MDD| < |SPY MDD|, >= 30 trades).
    Candidate: a connected (>= 2 cells) passing region in both samples at 20 bp, and passing cells
    in both samples for the same variant and pair at 40 bp. Information only: CAGR rank without
    the MDD condition, DD-15% matched return, worst calendar year, volatility; taken vs missed
    inside the band (per-signal return, signal-day cap-rank quartiles, share of +50% signals
    bought); capacity for $100k and $1M accounts (order = 1/20 of equity at the previous close
    over the name's 20-day average dollar volume on the signal day: median and share above 5%).
    Index check (beta, down capture, excess 1993-98 / 1999-2003 / 2004-16 / 2017-23) and DSR
    (trials of Stages B, C and D) only for candidates; PBO information only; holdout unused; no
    change after results. Runner lab/missed_study.py (results lab_crsp/stagec_missed_daily3000).
    Design: docs/research/lab/2026-10-27_stage_d_design.md.
    Result (2026-10-27, run 11:22-15:04 KST): reproduction of Stage C's C2 within 1e-5 on 1,443 of
    1,458 cells (median 1e-6); the other 15, all E8 (time-series momentum vs T-bills) with X7/X8,
    differ by up to 0.9% because the T-bill series fetched for the v2 tables differs slightly from
    Stage C's (E8 is the only entry reading it); no effect on the verdict, so the run was not
    stopped. No candidate: no variant has a connected passing region in both samples at 20 bp.
    Pass cells (20 bp, 1993-2023 / 2017-2023): all x dollar volume (Stage C) 17 / 22 is the most;
    smallest-first 5-6 / 0-2 with negative median CAGR in 2017-2023 and higher volatility.
    Bought signals' per-signal return stays below the missed ones in every variant even when the
    bought names move to cap rank ~2,200 (0.5% vs 1.0-1.3%, 1993-2023): the gap is not a size
    effect (hypothesis: timing of free slots). At $1M, smallest-first orders exceed 5% of 20-day
    dollar volume in ~20% of 1993-2023 trades. Trials +26,244 (Drive log, not merged). Record:
    docs/research/lab/2026-10-27_stage_d_results.md.
    Follow-up (timing diagnosis, no new strategy): paired per cell, missed signals are not
    consistently better than bought ones (missed higher in 54% / 31% of the 81 canonical cells,
    median gap +0.03 / -0.31 pp); the earlier gap came from comparing separate medians. Record:
    docs/research/lab/2026-10-27_stage_d_timing.md.
83. Stage E: pre-buy screening of the Stage C signals, with and without the 20-slot limit (user
    request 2026-10-27; registered before any run). A signal is bought only if its stock passes one
    screen on the signal day (data up to that close). Sixteen screens, each alone: none; exclusion
    x_ivol 20, x_volatility 20, x_lottery 20, x_extended 25, x_downtrend 0, x_weak_industry 30,
    x_overextended 10 (no trend template, as requested in 81); selection keeping the day's top 30% of
    the eligible names by s_rs, s_quality (12), s_efficiency (6), s_smooth (12), s_high52, s_lowvol,
    s_dd_shallow (12), s_rs_spy (6). Entries E1-E9, exits X1-X9 (3 x 3), universe and hygiene as 81.
    Unlimited view: every passing signal traded on its own (per-signal table: count, expectancy, win
    rate, payoff, share >= +50%) and, on each pair's canonical cell, a calendar-time portfolio (each
    day all open positions in equal weight, fully invested while any is open, else T-bills, 20 bp on
    each position's entry and exit, daily re-weighting free) with CAGR, MDD and median positions.
    20-slot view: the Stage C account replayed from the per-signal tables with the screen as
    keep-mask (dollar-volume order, 20 bp). The main verdict is paired per cell against 'none' (the
    Stage D lesson): for each screen the 729 cells per sample give the share of cells improved and
    the median paired difference of per-signal expectancy (unlimited) and of CAGR and MDD (20-slot).
    A screen 'helps' when in both samples >= 60% of the cells improve and the median paired
    difference > 0 (expectancy for unlimited, CAGR for 20-slot). Also shown: signals left vs none,
    share of signals the 20-slot account bought, 20-slot gate passes (as 81) and candidates
    (connected region in both samples, rechecked at 40 bp). Screen combinations are not run now;
    they would be registered under a new number after the user decides. PBO information only, DSR
    only for candidates, holdout unused, nothing changed after results. Runner
    lab/screen_e_study.py (results lab_crsp/stagec_screens_daily3000).
    Design: docs/research/lab/2026-10-27_stage_e_design.md.
    Result (2026-10-27, run 19:38-22:35 KST): helps (registered rule) unlimited: x_ivol, x_volatility,
    x_weak_industry, x_overextended; 20-slot: s_efficiency, x_weak_industry, x_overextended. Effects
    small (median paired +0.04-0.16 pp per signal, +0.7-1.5 pp CAGR); 20-slot median CAGR stays 3-5%.
    s_lowvol and s_dd_shallow shallow the MDD in 90-99% of cells (+8-24 pp) with little CAGR gain.
    Four 20-slot candidates (all E5 pullback x X1 / X9; screens s_high52, s_lowvol, s_rs_spy,
    x_weak_industry), all passing at 40 bp, but DSR 0.00 (N 55,000) and at most 0.17 with a robust
    Sharpe dispersion and N 1,169; most lost to SPY in 1993-98 and led in 1999-2003. No holdout
    candidate. Calendar-time (unlimited) portfolios hold a median 250-930 names, CAGR 1-6%.
    Trials +23,328 (Drive log, not merged). Record: docs/research/lab/2026-10-27_stage_e_results.md.
84. Stage F: combinations of the Stage E screens that helped (user choice 2026-10-28; registered
    before any run). Everything but the screen is Stage E's (E1-E9, X1-X9 3 x 3, daily top 3,000,
    hygiene, 20 bp, both views). Each screen is judged alone exactly as in 83 (s_efficiency's top 30%
    ranked among the hygiene-eligible names, never re-ranked after other screens); a combination buys
    only stocks passing all of its screens (AND). F1 = x_weak_industry 30 + x_overextended 10;
    F2 = F1 + x_ivol 20; F3 = F1 + s_efficiency (6) top 30%; F4 = F1 + x_ivol + s_efficiency;
    F5 = F1 + x_ivol + x_volatility 20. 'none' and the five singles are re-run in the same job and
    must reproduce Stage E. Verdicts fixed before results: (1) vs none, Stage E's rule (both samples
    >= 60% of cells better and median paired difference > 0; expectancy unlimited, CAGR 20-slot, MDD
    shown); (2) main verdict 'stacking': each combo vs its best component on the same cells with the
    same rule in both samples; the best component is chosen per view by the two-sample mean of its
    median paired difference vs none; (3) candidates as 81-83 (connected passing region >= 2 cells in
    both samples, 40 bp recheck), index check and DSR only for candidates (N = Stages B-F, ~62,290,
    and 1,169; IQR-dispersion variant shown); (4) information: 15%-drawdown target return, signals
    left, share bought by the 20-slot account. Limit stated in advance: the components were picked
    from Stage E on the same samples, so passing (1) is weak new evidence; (2) is the question. Only
    F1-F5 are logged as trials (7,290). Holdout unused, nothing changed after results. Runner
    lab/combo_f_study.py (results lab_crsp/stagec_combos_daily3000).
    Design: docs/research/lab/2026-10-28_stage_f_design.md.
    Result (2026-10-28, run 11:27-14:09 KST): reproduction exact ('none' and the five singles,
    8,748 rows, max CAGR/MDD difference 3e-6). (1) all five combos help vs none in both views.
    (2) stacking: F3 (weak industry + overextended + efficiency) beats its best single in both views
    (unlimited vs x_weak_industry 78% / 67% of cells, +0.17 / +0.07 pp per signal; 20-slot vs
    s_efficiency 70% / 61%, +1.0 / +1.1 pp CAGR); F1 in the 20-slot view only (72% / 61%); F2, F4,
    F5 fail in 2017-2023 (47-59% of cells). 20-slot median CAGR F3 5.3% / 5.1% (none 3.0% / 3.3%,
    SPY 9.9% / 12.7%). (3) five combo candidates (F1 E2xX1, F3 E5xX5, F3 E9xX1, F3 E9xX2, F4 E5xX1),
    all passing at 40 bp, all losing to SPY in 1993-98 and leading in 1999-2003; DSR 0.00 (N 62,290)
    and at most 0.25 (IQR dispersion, N 1,169). No holdout candidate. Trials +7,290 (Drive log, not
    merged). Record: docs/research/lab/2026-10-28_stage_f_results.md.
85. Stage G: tails, SPY-relative scoring and extreme-event entries (user approval 2026-10-28 of the
    order: (1) tail analysis + SPY-relative scoring, (2) extreme-event entries, (3) walk-forward
    selection, designed later). Registered before any run. Already seen before the design: in Stage C
    canonical cells the top 5% of signals give 73-145% of net profit, signals beyond mean + 2 sd
    (1.5-3.5%) give 60-110%, median signal -3 to -7%. G-1 (descriptive, no new trials): Stage C v2
    per-signal tables (daily top 3,000, hygiene), E1-E9 x X1-X9 all cells, equal money per signal,
    samples 1993-2023 / 2017-2023 plus four non-overlapping signal-date periods 1993-99, 2000-08,
    2009-16, 2017-23. (a) Tail concentration: share of net profit from the top 1/2/5% of signals,
    expectancy without them, skew, big-winner share under B50 (return >= +50%), B5R (>= 5R, R = 2 x
    ATR14 on the signal day / entry price) and B2S (> mean + 2 sd of the same cell's signals that
    were sold in the 365 days before the signal day; days with < 30 such signals skipped). (b) Excess
    over SPY on the same holding window (entry open -> sale open) and over an equal-weight universe
    index (hygiene-eligible top 3,000, daily re-weighted, close-based: signal-day close -> close before
    the sale). (c) What big winners looked like on the signal day: E1-E9 canonical signals pooled per
    stock-day, exit X1 (25% trailing) main and X9 (k 2) secondary, B5R main; 40 features fixed in the
    design memo (price/volume 20, size 2, industry 1, market 6, screens 11); medians, univariate AUC,
    decile lift. A feature 'separates' when AUC >= 0.55 (or <= 0.45) in both halves 1993-2007 and
    2008-2023 and AUC - 0.5 has the same sign in all four periods; chance count from 200 label
    shuffles within years, and for the six market features (same value for every signal of a day)
    also from 200 month-block shuffles (months permuted, labels drawn from the paired month), judged
    by the stricter of the two. SPY excess uses the exact signal window (open to open). Rule: >= 3 separating features and above the placebo 95th percentile ->
    (3) is a walk-forward model of the big-winner probability; otherwise big winners are a sizing
    problem (pyramiding, D). G-2 (registered now, run after G-1 at night): first-day entries V1 1-day
    return z > {2, 2.5, 3} (63-day sd) closing in the top 25% of the range; V2 5-day z > {2, 2.5, 3};
    V3 log-volume z (50 days) > {3, 4, 5} and close > open; V4 true range > {2, 2.5, 3} x ATR20 and
    close > open; V5 new 252-day closing high and volume >= {1.5, 2, 3} x 50-day average; V6 the
    previous day's 20-day range in the lowest {10, 20, 30}% of the past year and close above the
    prior 20-day high. Judged per signal (no slot limit) with X1-X9 and the measures of G-1, against
    E1-E9; trials +972 (6 x 81 x 2). Holdout unused; nothing changed after results.
    Design: docs/research/lab/2026-10-28_stage_g_design.md.
    G-1 result (2026-10-28, run 15:20-15:31 KST): in 89% / 100% (1993-2023 / 2017-2023) of the
    cells with positive net profit the top 5% of signals make all of it or more; median signal
    -2.1% / -2.5%, skew 7.3 / 5.8. Signals beat SPY over their own window in 36% / 34% (median
    excess -2.4% / -2.8%; mean excess > 0 in 32% / 3% of cells, 55% in 2000-08); big winners (5R)
    beat it by +47% / +53%. Long-holding exits (X1, X9) have the most big winners, X6/X7 almost
    none. (c) X1, B5R: 8 separating features (ATR%, idiosyncratic vol, max 1-day return, cap rank,
    turnover, distance from 52-week low and high, shallow drawdown), none of the market six; placebo
    95th percentile 0 (both kinds), so by rule (3) is a walk-forward big-winner model. Caveat: the
    eight mostly mean "low volatility", which the ATR-scaled 5R makes easier to reach; under B50/B2S
    they fail and flip sign in 2017-23 (only low price, and the term spread for B2S, pass); pooled
    signals overlap 96% within symbols. Record: docs/research/lab/2026-10-28_stage_g_results.md.
    G-2 result (2026-10-28, run 17:39-18:31 KST): V1-V6 are no better than E1-E9 per signal: big
    winners (5R) 4.3-6.5% vs 4.0-6.2% (median over cells, 1993-2023), median SPY excess -1.9 to
    -3.2% vs -1.6 to -3.3%, signals beating SPY 35-36%; mean excess > 0 only for E9 and V5 in
    1993-2023 and for none in 2017-2023. V1 z > 2 fires on 2.3% of eligible stock-days.
    Trials +972. Same record.
86. Stage H: picking big winners walk-forward, with a 1%-rule account (user choice 2026-10-28:
    account A = 1% risk per trade, 10% per-stock cap, at most 10 stocks; analyse both with and
    without the stock-count limit). Registered before any run. Stop = entry - k x ATR14 (signal
    day), k 1.5 / 2 / 3; shares = equity x 1% / (entry - stop), capped at 10% of equity; no leverage;
    no re-entry for 20 sessions after any exit; T-bill cash; 20 bp (candidates 40 bp). Entries: E1-E9
    and V1-V6 canonical signals pooled per stock-day with 15 entry flags; exits H1 = 25% trailing or
    ATR stop (new tables) and H9 = Stage C X9 (2 x 3 settings). Target: contribution w x return
    >= +5% of equity (w = min(1% / stop%, 10%)), i.e. 5R uncapped or +50% capped; secondary B50 and
    SPY excess > 0. Features: G-1's 40 + entry flags, training percentiles; with and without ATR%.
    Models (numpy): L2 logistic (lambda 1, main) and a rank average with training-set directions.
    Walk-forward: first fit 1993-1999, evaluated 2000-2023, refit each January on trades closed
    before it. Placebo: training labels shuffled by stock blocks each year, 100 times. Accounts:
    10-stock (buy order by score vs dollar volume vs 100 random orders) and no stock limit (each
    signal at its 1%-rule weight; calendar-time portfolio scaled to 100% exposure, gross exposure
    shown; model as a filter: training top-30% score vs all). Capped / uncapped trades shown apart.
    Verdicts per setting (main model): (1) AUC >= 0.55 in 2000-2011 and 2012-2023 and above the
    placebo 95th percentile; (2) 10-stock: score order beats dollar volume and the random median in
    CAGR in both halves and in >= 60% of years; no limit: top-30% mean contribution above all in
    both halves; (3) candidate: 10-stock CAGR > SPY and |MDD| < |SPY MDD| in 2000-2023 and
    2017-2023 with >= 30 trades, >= 2 of the 3 k values, still at 40 bp; DSR for candidates only.
    Holdout unused. Design: docs/research/lab/2026-10-28_stage_h_design.md.
    Result (2026-10-28, run 18:32-20:34 KST): no setting passes. (1) AUC 0.53-0.57 (2000-2011) /
    0.58-0.62 (2012-2023); only H1 k 3 passes; for H9 the stock-block placebo is higher in
    2000-2011 (year base rates). (2) 10-stock: 0/6 (score order beats dollar volume in 2000-2011 but
    not in 2012-2023); no limit: 3/6 (H1). (3) no candidate. H1 10-stock score order 2000-2023 CAGR
    10.5-13.1%, MDD -32 to -40% (SPY 7.0% / -55%, dollar-volume order 2.7-4.0% / -68 to -82%,
    random median 7.3-7.9%), but 2017-2023 5.2-10.7% vs SPY 13.2%; the gain is in 2000-2011.
    58-93% of signals hit the 10% cap; capped trades contributed more. ATR% in/out changes AUC by
    <= 0.007. Record: docs/research/lab/2026-10-28_stage_h_results.md.
87. Stage I: each buy strategy alone in the 1%-rule account (user request 2026-10-28 22:57 KST:
    test each buy strategy separately). Registered before any run. Entries E1-E9 and V1-V6, each
    alone at its middle value, no model; baseline E0 = random buys (each hygiene-eligible stock-day
    with probability 1%, seeds 1-5, new tables). Exits H1 (25% trailing or ATR k stop) and H9
    (Stage C X9), k 1.5 / 2 / 3. Account A (1% risk, 10% per stock, 10 stocks, 20-session re-entry
    ban, 20 bp, T-bill cash) filled in 100 random orders (median and distribution; dollar volume
    shown), and no stock limit (each signal at its weight, calendar-time portfolio scaled to 100%).
    Periods 1993-2023, 2017-2023, halves 1993-2007 / 2008-2023, 2000-2023 for reference; holdout
    unused. Verdicts: (1) meaningful buy, per exit, >= 2 of 3 k, both halves: (a) no limit: mean
    contribution above E0's; (b) 10 stocks: median CAGR over random orders above the median of E0's
    500 accounts (percentile in E0 shown). (2) candidate: 10-stock median account with CAGR > SPY
    and |MDD| < |SPY MDD| in 1993-2023 and 2017-2023, >= 30 trades, >= 2 of 3 k, and at 40 bp;
    DSR for candidates (+90 trials, E0 not counted). Design:
    docs/research/lab/2026-10-29_stage_i_design.md.
    Result (2026-10-28, run 23:06-23:24 KST): no buy strategy is clearly better than random buys.
    (1a) no limit: 3 of 30 (E6, E8 with H1; E7 with H9), by +0.01 to +0.1 pp per trade; (1b)
    10 stocks: 1 of 30 (V3 volume burst with H1, E0 percentile 73% / 58% at k 2). (2) no candidate:
    best 1993-2023 V3 x H1 k 2 10.6% / -45% (SPY 9.9% / -55%) but 2017-2023 6.2% vs 13.2%. Random
    buys E0 with the same exits and sizing: 10-stock median 9.2% (H1) / 7.3% (H9) in 1993-2023.
    52-week-high entries (E3, V5) fall to the 3-6th percentile of E0 in 2008-2023. 40 bp recheck and
    DSR not needed. Record: docs/research/lab/2026-10-29_stage_i_results.md.
88. Stage J: buy rules in pairs (user proposal 2026-10-28 23:37 KST; registered before any run).
    The 15 buy rules (E1-E9, V1-V6 at their middle values) in all 105 pairs: buy at the next open
    after the later of the two first-day signals when both fire on the same stock within 10 trading
    days (either order; same day counts). The later signal's stored table row gives the exit, so no
    engine run except E0 x X1. Exits H1 k 2, H1 k 3 and X1 (25% trailing only, fixed 10% weight).
    Account A (1% risk, 10% cap, 10 stocks, 20-session re-entry ban, 20 bp; 100 random orders,
    median) and no stock limit (mean contribution). Baseline: random buys E0 thinned to the nearest
    of 0.02 / 0.05 / 0.1 / 0.2 / 0.4% of stock-days (5 seeds x 100 orders). Verdicts as 87 (a) and
    (b), both halves, >= 2 of 3 exits; pairs with < 30 trades excluded. Chance count: 200 thinned
    random pseudo-pairs (40 per frequency bin, 20 orders) give a pass rate p0; information only if
    the pass count exceeds the 95th percentile of Binomial(N, p0). Candidates as 87. Stacking vs the
    better single (singles recomputed here). Trials +315. Three-rule combinations later, seeded by
    passing pairs. Design: docs/research/lab/2026-10-29_stage_j_design.md.
    Result (2026-10-29, run 23:54-00:00 KST; runner checked first, 40 bp recheck and stacking
    figure added, design unchanged): no information in pairing. Passing pairs (a) 10 / 105, (b)
    18 / 105, below the chance count from 200 pseudo-pairs (p0 22.5% / 20.5%, expected 23.6 / 21.5,
    95th percentile 31 / 28; (a) this low has probability 0.0004). No pair had < 30 trades. No
    candidate: 4 pair x exit rows beat SPY in both 1993-2023 and 2017-2023 (all X1: E2xE8, E2xV6,
    E4xV1, V1xV6), none with 2 of 3 exits; 40 bp and DSR not needed. Best by mean over exits,
    1993-2023 10-stock median CAGR: V1xV6 11.7%, V3xV5 11.7%, E2xE8 11.7% (SPY 9.9%; same-frequency
    E0 8.2-10.2%). Stacking vs the better single: 54 / 55 / 36 of 105 (H1 k2 / H1 k3 / X1), median
    +0.11 / +0.03 / -0.37 pp. Pairs run at 0.2-33 signals a day (median 5.9). Singles reproduce
    Stage I (same signal counts, CAGR within 0.6 pp, same (b) verdicts). Seeding three-rule
    combinations from passing pairs would seed from noise; left to the user.
    Record: docs/research/lab/2026-10-29_stage_j_results.md.
89. Stage J3: buy rules in threes (user decision 2026-10-29 10:18 KST, regardless of the Stage J
    result; registered before any run). All 455 triples of the 15 rules (not seeded by passing
    pairs): buy at the next open after the latest of three first-day signals on the same stock when
    the earliest and latest are 0-10 trading days apart (any order, same day counts); the latest
    rule's stored table row gives the exit; a new triple signal after all three fire again (holding
    and re-entry ban as the account rules). Everything else as 88 (exits H1 k2 / H1 k3 / X1, account
    A with 100 random orders and no stock limit, periods, verdicts (a) and (b), < 30 trades excluded,
    candidates, 40 bp, DSR). E0 bins add 0.002%, 0.005% and 0.01% (8 bins, 0.002-0.4% of
    stock-days, about 0.04-8 signals a day); pseudo-triples 100 per bin x 20 orders (800); chance
    count as 88 (per-bin p0 shown). Singles and pairs re-run in the same job (must equal Stage J);
    stacking vs the best of the three pairs and of the three singles. Trials +1,365. Figures changed
    at the user's request: no signals-per-day figure; per-signal return (%, 20 bp, no stock limit)
    histograms (all triples' signals vs same-frequency E0 mixed by bin share, halves, per exit; top 5
    (b)-passing triples by 1993-2023 10-stock CAGR at H1 k3, or overall top 5, vs E0 at H1 k3);
    10-stock CAGR in excess of the same-frequency E0 median, triples vs the 800 pseudo-triples, with
    the share beyond the pseudo 95th percentile and a rank test (the Stage J memo's signals-per-day
    figure is replaced the same way); stacking. stats.csv per triple x exit (1993-2023 signals):
    signals, mean, median, share >= +50%, share <= -20%, mean difference vs same-frequency E0 with a
    1,000-draw bootstrap 95% CI, Mann-Whitney U two-sided p (normal approximation, tie correction)
    and P(triple > E0), KS statistic; the same on the pseudo-triples, each against E0 without its own
    seed, and the share with p < 0.05 shown side by side. Statistical meaning only if the triples'
    p < 0.05 share clearly exceeds the pseudo-triples' share (and 5%), never from one p value; no
    statistics under 10 signals. Holdout unused. Runner lab/pair_study.py --size 3 (results
    lab_crsp/stage_j3_triples). Design: docs/research/lab/2026-10-29_stage_j3_design.md (amended
    before any run, 10:30 KST).
    Result (2026-10-29, run 10:31-11:14 KST, daytime CPU limit): 455 triples judged (0.05-19.5
    signals a day, median 1.2; none under 30 trades). (b) 10-stock: 118 pass, above chance (p0 18.75%,
    expected 85, 95th percentile 99) - but only from 1993-2007 (excess over same-frequency E0 +0.7 to
    +1.5 pp, 11-14% beyond the pseudo 95th percentile, rank test p < 0.001); in 2008-2023 equal to or
    below the pseudo-triples. (a) no limit: 24 pass, far below chance (expected 108). Per-signal
    returns differ from E0 (p < 0.05 in 65% of triple x exit cells vs 4.2% of pseudo cells) but the
    mean is lower (CI above 0 in 3.8%, below 0 in 48%; fewer -20% losses, and in 2008-2023 fewer +50%
    winners). Candidates (as 87): 5 at 20 bp; with 2 exits still at 40 bp E2xE5xV2 (H1 k3, X1) and
    E4xV3xV5 (H1 k2, X1), 2017-2023 CAGR 13.2-15.8% vs SPY 13.2%; DSR (N 65,218) 0.93-0.997 tests
    Sharpe > 0 only; PSR vs SPY's or E0's Sharpe 0.60-0.93; pseudo-triples pass the candidate rule
    at 0.38% (triples 1.1%). Stacking: above the best of their three pairs in 35-41% (median -0.4 pp),
    above the best single in 53-65%. Singles and pairs equal Stage J exactly; pair verdicts unchanged
    under 8 bins. Frequency: best relative results at 0.5-2 signals a day, worse below 0.1. Next
    step chosen by the user: many more exits (to be registered). Record:
    docs/research/lab/2026-10-29_stage_j3_results.md.
90. Stage L: many more exits for the same buy sets (user decision 2026-10-29; registered before any
    run). Eleven exits, one value each: X1 (25% trailing only, fixed 10% weight), H1 (X1 + ATR14 x3
    stop), CH (chandelier, close < peak - ATR22 x3; sizing stop ATR22 x3), PS (parabolic SAR flip,
    0.02 / max 0.2, + ATR x3), LB (20-day low break + ATR x3), MA (50-day MA break + ATR x3), H9 (ATR
    x3 + 2R breakeven + 60-day time stop), TP (half sold at the next open after a close >= +50%, the
    rest H1), ST (ATR14 x5 stop only), RS (close > SMA5 or RSI2 > 90, + ATR x3), MN (126-day return <
    0, + ATR x3); stops -> 1% rule (10% cap), no stop -> fixed 10%. Buy sets, filter, account and
    periods as 89 (singles 15, pairs 105, triples 455; 10 stocks, 20-session ban, 20 bp, 100 random
    orders; no limit). Baselines per exit: E0 in the 8 bins (5 seeds x 100 orders), pseudo-triples
    40 per bin x 20 orders, and E0 at 1% for an exit-character table. Verdicts per exit as 89 ((a),
    (b), both halves, < 30 trades excluded, chance count from the pseudo-triples), summarised as the
    number of the 11 exits with information; candidates: SPY in 1993-2023 and 2017-2023 with >= 30
    trades under >= 3 of the 11 exits, rerun at 40 bp and still >= 3; DSR (N 65,218 + 4,600) and PSR
    vs SPY / E0 Sharpe for candidates only; per-signal statistics per exit as 89. Exit-character
    table (E0: 10-stock CAGR/MDD, holding days, stop-out, loss, big-winner and partial shares,
    per-signal mean/median/+50%/-20%; singles' median CAGR); figures: E0 return histograms (11),
    excess-return histograms per exit (triples, pairs vs pseudo), exit x single heatmap (RS shown as
    values outside the colour range), candidate histograms; no signals-per-day figure. Trials
    +4,600. Engine tables (97 jobs, 125 cells): the 15 rules and E0 under PS, LB, MA, RS, MN, ST and
    E0 under CH; reused: X1, H1 k3, H9 k3 and the rules' CH (Stage C X2 k 3, the same rule); TP =
    H1 k3 rows with the engine's take_profit_pct rule applied from prices (the signal-table mode has
    no partial sale), replayed with the new optional partial sale in pick_study.replay_risk
    (unchanged without it, tested). Dry-run notes before the run: RS holds a median of 1 day and is
    eaten by costs (E0 10-stock CAGR -24% a year); H9 and ST keep winners to the end (per-signal
    mean +27% / +62%); short exits (MA, MN, PS, LB, CH: 4-27 days) give E0 10-stock CAGR -0.2-4.9%.
    Time estimate 2-3 h at night. Holdout unused. Runner lab/exit_study.py (results
    lab_crsp/stage_l_exits). Design: docs/research/lab/2026-10-29_stage_l_design.md.
    Result (2026-10-29, run 13:30-16:29 KST under the daytime CPU limit; engine 24 min): triples
    show information in (b) under 7 of 11 exits (CH, PS, LB, MA, MN, RS, TP) and in (a) under 5 (CH,
    PS, LB, MA, MN); none under X1, H1, H9, ST. Mostly a mechanical effect of fast exits: under MA and
    MN random buys are sold after a median 3.6 / 8 days, the triples hold 32 / 49 (trend-type buys
    start in the opposite state of the exit condition); MA: 13 of 15 singles beat random in both
    halves. Holding periods match random under CH, PS, RS (CH only in 1993-2007). Absolute results
    fall with faster exits (triples' median 10-stock CAGR X1 9.7%, H1 9.0%, TP 8.0%, MN 7.8%, MA
    6.8%, LB 5.6%, CH 5.0%, PS 2.0%, RS -4.2%; SPY 9.9%). E0 (1%) exit character: X1 9.8% / -56%,
    141 days; H1 8.9% / -45%; RS -24.4% / -100%, 1 day (eaten by 20 bp costs). Per-signal returns
    differ from E0 under every exit (p < 0.05 in 51-97% of cells vs 4-10% of pseudo cells); the mean
    is higher only under the fast exits (CI above 0: MA 97%, MN 93%, LB 73%, CH 51%) and lower under
    the long ones (X1, H1, H9, ST, TP). No candidate: at most 2 exits pass the SPY test (4 triples);
    pseudo-triples 19 of 3,520 cells, none with >= 3 exits. 40 bp and DSR not needed. Limit: a
    random baseline that does not start in the exit state would be needed to separate forecasting
    from the mechanical effect (not registered). Record: docs/research/lab/2026-10-29_stage_l_results.md.
91. Stage K: stock-selection rules one at a time (user decision 2026-10-31 21:19 KST, card after
    Stage L; registered before any run). Question: among the stocks that signalled, does keeping only
    those with one feature beat keeping the same number of stocks at random on the same days? Three
    signal generators from the saved Stage I tables (no engine run): E0 random 1% (5 seeds, main
    generator), V3 volume burst z4, E2 golden cross; exits H1 k2 / H1 k3 / X1 (long-hold exits: best in
    absolute terms and without mechanical effect in Stage L); filter, account A (1% rule, 10% cap, 10
    stocks, 20-session ban, 20 bp, T-bill cash, 100 random orders), no-limit contribution and periods
    as 87-89. Fourteen features, each as the favoured 30% and the opposite 30% of the day's hygiene
    universe (percentile on the signal day, no lookahead): K1 log price (low), K2 63-day idiosyncratic
    vol vs SPY (low), K3 turnover (high), K4 cap rank (mid 1,001-2,000 vs large / small, shown only),
    K5 12-1 month return (low), K6 industry RS 6-1 (high), K7 36-month return (low), K8 60-day vol
    (low), K9 Kaufman efficiency 6m (high), K10 IBD RS (high), K11 52-week-high proximity (high), K12
    63-day dollar volume (low), K13 12-month drawdown shallow (high), K14 3-month accumulation (high);
    K1-K3, K5-K8 are the hypothesis set from Stage H coefficients and Stage E screens (same data, so
    a survival check, not an independent confirmation), the rest exploratory. 29 lines x 3 generators x
    3 exits = 261 settings; trials +261. Null per line: 40 day-matched pseudo rules (the same
    generator's signals, on each day the same number kept at random; 20 orders each), so only "which
    stock" differs. Verdicts as 87: (a) no-limit contribution and (b) 10-stock median CAGR above the
    pseudo median in both halves under >= 2 of 3 exits; feature information = favoured side passes (b)
    and the opposite side sits below the pseudo median in both halves (E0 decides; V3, E2 reported
    for direction); chance counts from pseudo-vs-pseudo pass rates, Binomial(29, p0) 95th percentile,
    the same for pseudo pairs; candidates as 87 (SPY in 1993-2023 and 2017-2023, >= 30 trades, >= 2
    exits, still at 40 bp), DSR (N 69,818 + 261) and PSR for candidates only; no bar lowered. Per-signal
    return statistics vs the line's pseudo signals as 89 (bootstrap CI, Mann-Whitney, KS, p < 0.05
    share vs the pseudo share; no signals-per-day figure). Also shown per line: kept share and signals
    a day (table), median cap rank of filled trades, stop-out and big-winner shares, holding days,
    2017-2023. Figures: feature points over the pseudo 5-95% band (E0; V3/E2), per-signal return
    histograms favoured vs pseudo, excess-CAGR histogram of the 87 lines vs pseudo, CAGR vs median cap
    rank, candidate histograms. Limits: one cut (30%), features overlap (price, size, ivol, dollar
    volume), selection only among signalled stocks. Holdout unused. Runner lab/select_study.py (new
    scores for log price, idiosyncratic vol and 36-month return added to screens.SELECT_SCORES without
    changing existing results; results lab_crsp/stage_k_select). Design:
    docs/research/lab/2026-10-31_stage_k_design.md.
    Result (2026-10-31, run 21:48-23:18 KST; runner 53f310e): two new scores were added (s_low_price,
    s_low_ivol, kept out of the score_study / screen_study menus; x_ivol unchanged); K7 used the
    identical existing s_reversal(36). Lines: no generator beats chance (E0 (a) 8 / 95th percentile
    10, (b) 3 / 8; V3 8 / 10, 2 / 10; E2 10 / 11, 5 / 9; no line under 30 trades). Features: E0 has
    information in K1 low price, K2 low idiosyncratic vol and K8 low 60-day vol (3 vs pseudo-pair
    expectation 0.43, 95th percentile 2); E2 in K1, K6 industry RS, K11 52-week-high proximity (3 vs
    2); V3 1 (K14). The information is mostly on the side to avoid: E0 mean over exits, 1993-2023
    10-stock CAGR minus the pseudo median, opposite sides -7.3 pp (high ivol), -6.6 (high vol), -5.0
    (deep drawdown), -4.3 (far from the 52-week high), small caps -3.6; favoured sides +0.5 (low
    ivol), +0.8 (low vol), large caps +0.4, only low price +3.1 (+5.1 in 1993-2007, +1.1 in
    2008-2023; 2017-2023 CAGR 4.4-8.9% vs SPY 13.2%). Of 261 cells 3% beat the pseudo 95th
    percentile and 21-22% fell below its 5th. Hypothesis set: K1, K2, K8 survive; K3 reversed (high
    turnover -4.3 pp); size favours large, not mid (rank correlation of cap-rank shift with excess
    -0.58). Per-signal returns differ from the pseudo signals in 87% of cells (pseudo vs pseudo 0.8%,
    a conservative null because pseudo rules overlap); CI above 0 in 28%, below in 48%; low vol keeps
    -20% losses at about 1% (pseudo 7%), also under X1. No candidate: K14 x V3 passed SPY under H1 k2
    and X1 at 20 bp, only X1 at 40 bp (DSR 0.81 / 0.67, PSR vs SPY 0.82 / 0.68). Trials +261.
    Record: docs/research/lab/2026-10-31_stage_k_results.md.

92. Stage M: a fixed "avoid" exclusion re-tested across all entries and exits (user decision
    2026-11-01 02:46 KST, card after Stage K; registered before any run; POST-HOC: the exclusions
    were chosen after seeing Stage K, so a pass means "holds across the other entries and exits of
    the same data", not independent confirmation). Question: with the signal-day exclusion in place,
    does the 10-stock account beat a same-day random exclusion of the same count across the 15 entries
    x 11 Stage L exits, does the 2017-2023 gap to SPY shrink, and does a candidate appear? Three
    exclusion rules, one cut (30% of the day's hygiene universe, as 91): M1 top-30% idiosyncratic vol
    (63d vs SPY), M2 top-30% 60-day vol, M3 union of top-30% ivol / deepest-30% 12-month drawdown /
    farthest-30% from the 52-week high (excluded share reported). No cap or price exclusion (user
    rule: small caps stay). Entries: E1-E9, V1-V6 and E0 (5 seeds) from the saved Stage L tables
    (exit_study.table_of; no engine run); exits: the 11 of 90 with their registered values; account A
    and no-limit contribution, periods, costs as 87-91. Baselines: no exclusion (= Stage L, checked
    first), 20 day-matched pseudo exclusions per cell (same count removed per day at random, 20
    orders each), SPY / SPY200 / EW. Verdicts: per cell (3 x 15 x 11 = 495) (a) contribution and (b)
    10-stock median CAGR above the pseudo median in both halves; chance per exit from
    pseudo-vs-pseudo pass rates, Binomial(15, p0) 95th percentile; a rule "has information" only if
    (b) exceeds the 95th percentile under >= 6 of the 11 exits; 2017-2023 gap = median change of the
    165 cells and the count of cells >= SPY before/after (shrunk / same / grown at +-1 pp); candidates
    as 90 (same rule x entry under >= 3 of 11 exits, 1993-2023 and 2017-2023 vs SPY on CAGR and MDD,
    >= 30 trades, still >= 3 at 40 bp), DSR (N 70,079 + 495) and PSR for candidates only; size
    diagnostic = rank correlation of the cap-rank shift with the CAGR change (|rho| >= 0.5 flagged as
    "not separated from size"); per-signal statistics vs the pseudo-kept signals as 89/91 (no
    signals-per-day figure); X1 (fixed 10% weight) reported separately for the sizing interaction.
    Trials +495. Figures: per-rule entry x exit heatmaps, per-signal return histograms rule vs
    pseudo, 2017-2023 CAGR before vs after scatter with the SPY line, excess histogram vs
    pseudo-vs-pseudo, CAGR change vs cap-rank change, candidate histograms. Holdout unused. Runner
    lab/exclude_study.py (results lab_crsp/stage_m_exclude). Design:
    docs/research/lab/2026-11-01_stage_m_design.md.
    Result (2026-11-01, run 03:12-04:14 KST; runner 7efff7c): excluded share of the buy rules'
    signals M1 29.0%, M2 28.6%, M3 41.9% (E0 29.8 / 29.5 / 47.1%); a missing feature value excludes
    nothing (0-0.9% of signals; not stated in the design). Reproduction: the 220 no-exclusion cells
    (15 rules + 5 E0 seeds x 11 exits, 3,740 values) equal Stage L's tables to 1.1e-16, with the
    T-bill cash series from Stage L's yfinance cache (a fresh download moved CAGR / MDD by ~1e-7).
    Verdict: no rule has information. (b) beats the Binomial(15, p0) 95th percentile under M1 2
    exits (H9, ST), M2 3 and M3 3 (PS, H9, ST) of the 11, below the registered 6; (a) under 9 / 10
    / 9 exits (all but RS; also not MA for M1, PS for M3), contribution about 1.2x the pseudo (M3 1.3x). 10-stock
    CAGR minus the pseudo median over the 165 cells: median +0.2 / +0.2 / +0.3 pp (1993-2007 -0.1 /
    -0.0 / -0.2, 2008-2023 +0.4 / +0.6 / +0.7; the 2008-2023 distribution is right of
    pseudo-vs-pseudo at p < 0.001, 1993-2007 not); (b) pass share 36-38% vs pseudo 25-26%. Against
    no exclusion: median cell CAGR 6.6% -> 6.8 / 6.8 / 6.6% (change +0.24 / +0.31 / +0.42 pp), MDD
    -53.3% -> -49.3 / -50.1 / -48.7%. 2017-2023 gap unchanged (median change +0.6 / +0.9 / +0.7 pp,
    pseudo +0.1 / +0.2 / +0.0; cells >= SPY 13.2% 0 -> 0 of 165; best 12.9% M2 x E9 x ST). No cell
    passed the SPY test at 20 bp (also none without exclusion), so no candidate, 40 bp run or DSR.
    Size: kept trades moved 260-360 cap ranks larger, rank correlation with the CAGR change -0.13 /
    -0.18 / -0.26 (not flagged). X1 (fixed 10% weight) same sign (+0.0 / +0.2 / +0.3 pp vs +0.2 /
    +0.2 / +0.3 for the 1%-rule exits). Per-signal returns: rule vs pseudo-kept p < 0.05 in 96-97%
    of cells (rule higher in 94-95%; pseudo vs pseudo 0.3-0.7%), median P(rule > pseudo) 0.52-0.53;
    under H1 -20% losses 2.3% vs 5.6% (1993-2007) and 1.8% vs 4.7% (2008-2023) with +50% winners
    unchanged. E0 (shown only): (b) passes under 8 / 8 / 10 exits, up to +2.1 pp (RS -1.8 to -2.0). Trials +495 (about 70,574).
    Record: docs/research/lab/2026-11-01_stage_m_results.md.

93. Stage N: account and sizing rules (user decision 2026-11-01 23:01 KST, card after Stage M;
    registered before any run). Question: Stage M improved per-signal quality but barely moved the
    10-stock account; does changing the account (slots, sizing, fill priority) let the signal quality
    reach the account (Q1), let entry rules beat same-account random entry more often (Q2), and give a
    candidate beating SPY (Q3)? Fixed: filter as 81-92 plus the M1 exclusion of 92 (post-hoc, stated);
    entries E1-E9, V1-V6 and E0 (5 seeds) from the saved Stage L tables; exits X1, H1, H9, ST (the
    long-hold exits of 90; X1 sized with ATR14 x3 as a sizing distance only). Account settings, two
    2-D grids sharing the slot axis (no 3-D exhaustive grid): slots N in {10, 20, 30, 50}; grid A
    sizing W in {W1 equal 1/N (comparison only, not the user's 1% rule), W2 min(r / stop distance,
    1/N), W3 min(r / stop distance, 2/N)} with r = 10% / N (N=10: 1%, the current account), random
    order; grid B fill priority P in {P0 random (100 orders), P1 lowest idiosyncratic vol first, P2
    largest cap first} at W2; 20 distinct settings. Rest as 87-92 (20-session ban, 20 bp, T-bill
    cash, periods, no holdout). Baselines: N=10/W2/P0 M1 cells must equal Stage M (checked first);
    per setting 10 day-matched pseudo exclusions (20 orders each, same order rule), the no-exclusion
    account, E0 under the same setting, SPY / SPY200 / EW. Verdicts: Q1 = median over the 60 entry x
    exit cells of (M1 CAGR - pseudo median); "transfer grew" only if some N >= 20 setting exceeds
    N=10/W2/P0 by >= 0.5 pp in both halves and its count of cells beyond the pseudo 95th percentile
    exceeds Binomial(60, p0) q95 (p0 from pseudo-vs-pseudo); transfer ratio (account excess /
    no-limit contribution excess) reported. Q2 = entries (of 15) whose median CAGR beats the same
    setting's E0 median in both halves under >= 3 of 4 exits, chance from E0 seed leave-one-out,
    Binomial(15, p0) q95. Q3 candidates: W2/W3 only, setting x entry with CAGR > SPY and |MDD| <
    |SPY MDD| in 1993-2023 and 2017-2023, >= 30 trades, under >= 2 of 4 exits, still >= 2 at 40 bp,
    and the same entry passing at an adjacent N in the same grid; DSR (N 70,574 + 1,200) and PSR vs
    SPY / same-setting E0 for candidates only. Per-signal statistics of the bought signals vs
    N=10/W2/P0 (bootstrap CI, Mann-Whitney, KS, +50% / -20% shares); no signals-per-day figure.
    Shown: average positions, cash share, fill rate, weight distribution and cap-bound share, cap
    rank of fills, turnover, order size vs dollar volume (100k / 1M accounts). Trials +1,200 (20 x
    15 x 4). Limits: one risk budget (10% total), no pyramiding (engine change), P1/P2 single orders,
    cells not independent. Runner lab/account_study.py (pick_study.replay_risk slots / w / key; no
    engine change; results lab_crsp/stage_n_account). Design:
    docs/research/lab/2026-11-01_stage_n_design.md.
    Result (2026-11-02, run 01:28-02:47 KST; runner 2c7ec59, aggregation rerun after renaming the
    per-signal null label, which read_csv read as missing): random orders reuse Stage M's draws (M1
    rule, pseudo 0-9) and Stage L's (no exclusion), so settings share random numbers; N=10 / W2 / P0
    (X1: W1) equals Stage M on 64 cells, 1,964 values, max difference 9.7e-17. Details fixed before
    the run (not in the design): Q1 counts cells whose 1993-2023 CAGR exceeds the 95th percentile of
    the 10 pseudo medians; Q2's p0 pools the 100 seed leave-one-out tests of the 20 settings (0.09);
    per-signal tests use the first random order vs N=10 / W2 / P0's first, null = its order 1 vs 0.
    Q1: transfer (median over 60 cells of M1 minus the pseudo median) +0.23 / +0.31 pp at the base
    (halves); no N >= 20 setting gained >= 0.5 pp in both halves (W1 +0.10-0.17 / +0.15-0.23, W2
    -0.06 to +0.05), so "transfer grew" is no; most random-order settings still had more cells
    beyond the pseudo 95th percentile than chance (15-30 vs q95 11-12). Transfer ratio rises with N
    only because per-signal contribution shrinks with 1/N. Q2: entries beating the same setting's
    E0 in both halves under >= 3 of 4 exits 0-1 at random order (q95 3); beyond chance only for P2
    at N=10 (4) and 20 (5), mainly because largest-first E0 fell (N=10: 9.0% -> 7.9%). Q3: 11 cells
    passed the SPY test, all under P1 / P2; only N10 / P1 x E5 (H1, H9) held >= 2 exits at 20 and 40
    bp, and N20 / P1 x E5 failed, so no candidate (no DSR). Medians over 60 cells: W2 random order
    CAGR 8.3% (N=10) -> 8.8% (N=50), MDD -44.8% -> -43.7%; W3 within 0.2 pp of W2; P1 8.9-9.3%,
    MDD -40 to -42%, but same-order E0 9.2-9.7% and 2017-2023 8.1-9.0% (SPY 9.9% / -55%, 2017-2023
    13.2%). Bought-signal returns: unchanged by slots / sizing (p < 0.05 in 0-3% of cells, null 5%);
    P1 differs in 52-62% (-20% losses 4.6-6.1% vs 11.7%), P2 in 7-10%. W2 trades bound by the 1/N
    cap 51% (W3 7%); positions ~N; $1M account at N=10: median order 2.1% of 20-day dollar volume,
    27% of orders above 5% (N=50: 0.4%, 3%). Trials +1,200 (about 71,774). Record:
    docs/research/lab/2026-11-01_stage_n_results.md.

94. Stage O: judge by drawdown-matched return (user decision 2026-11-02 21:57 KST, card after the
    Stage B-N synthesis, "change the criterion first"; registered before any run). Question: the
    Stage I-N criterion (CAGR > SPY and |MDD| < |SPY MDD| in 1993-2023 and 2017-2023) demanded both
    the return of a cap-weighted mega-cap index and a shallower drawdown; the user accepted the
    2017-2023 loss as structural (2026-11-02 21:47 KST). Re-score the Stage N grid with the user's
    goal metrics of 64-65 (lab/target.py), already registered but never used as the verdict: Q1 does
    any account setting x entry x exit beat, at a 15% drawdown budget, the SPY + T-bill mix and SPY200
    (+ T-bill) in 1993-2023 and both halves; Q2 does the exit order of 90 (long holds first) survive
    drawdown matching, since fast exits have shallower drawdowns; Q3 how much capital w* each account
    can use versus SPY200. Fixed: filter, entries (E1-E9, V1-V6, E0 5 seeds), exits X1 / H1 / H9 /
    ST, the 20 settings and the same 100 random orders (Stage M / L draws) as 93, M1 and no-exclusion
    accounts, no pseudo exclusions, 20 bp (40 bp for the candidate condition), T-bill cash, no
    holdout; the exit axis adds Stage L's other 7 exits at N=10 / W2 / P0 only. Metrics per curve:
    w* = largest weight on the 0.01 grid whose daily w x strategy + (1-w) x T-bill blend has
    1993-2023 MDD >= -15%; dd_cagr of that blend for 1993-2023, both halves and 2017-2023 at the
    full-period w* (half-refit w* reported for stability); 3-year calendar windows (29, step 1 year)
    share won and worst excess against each benchmark at its own w*; benchmarks SPY mix, SPY200, EW,
    each at its own w*; cell value = median over the 100 orders. Verdicts: repro first (plain CAGR /
    MDD must equal 93's accounts table, else no run); "goal-passing system" = setting x exit whose
    median dd_cagr over the 15 entries beats both benchmarks in the full period and both halves (the
    same setting's E0 shown, not required); "candidate" = W2 / W3 setting x entry x exit with
    dd_cagr above both benchmarks in all three periods, window share >= 0.5 against both, >= 30
    trades, >= 2 of 4 exits, still >= 2 at 40 bp, and the same entry passing at an adjacent N;
    2017-2023 reported, not gated; a candidate also beating the same cell's E0 in both halves is
    labelled "entry-specific", otherwise "system candidate"; chance from the 5 E0 seeds under the
    same test, Binomial(15, p0) q95; DSR (N 71,774, no new trials) and PSR vs the SPY mix for
    candidates only. Trials +0: the same strategies re-measured; the criterion was switched after
    seeing Stage N, so a passing cell is a candidate only until the user names it for the holdout.
    No lowering of the 15% budget, the two-halves condition or the two-benchmark condition if
    nothing passes. Limits: w* fitted on the full-period in-sample MDD (optimistic for all,
    half-refit shows instability), daily-rebalanced blend is an approximation with costs on the
    strategy side only, M1 post hoc, cells not independent. No new trades, so no return histogram
    (Stage N's stand). Runner lab/goal_study.py (account_study's table preparation and replay,
    target.fit_weights; no engine change; results lab_crsp/stage_o_goal, aggregates
    docs/research/lab/2026-11-02_stage_o/, figures figures/stage_o_goal/). Design:
    docs/research/lab/2026-11-02_stage_o_design.md.
    Result (2026-11-02, run 22:34-23:22 KST; runner df558e2): repro passed (2,560 cells, 28,160 plain
    CAGR / MDD / trade values equal Stage N to 9.7e-17). 3-year windows: 28 (1994-96 to 2021-23; the
    design's 29 counted 1993, which target.windows drops because the window starts 1993-02-01).
    Benchmarks at the 15% budget: SPY mix w* 0.25, 4.5% (halves 5.7 / 3.4%, 2017-2023 4.8%); SPY200
    w* 0.70, 6.8% (7.1 / 6.6%, 7.9%); EW w* 0.22, 4.4%. Q1: no goal-passing system (0 of 80 setting x
    exit medians beat SPY200 in any judged period; 29 beat the SPY mix in all three); system values
    4.0-5.4%, best N10 / W2 / P1 x X1 5.4% (w* 0.43, 2008-2023 4.0%), window share vs SPY200 0.21-0.36,
    vs the mix 0.39-0.71. No candidate: of 1,200 cells 431 beat the mix in all three periods, none
    beat SPY200 in all three (3 in the full period only: V6 x P1 x H1 at N20 / N30 7.4 / 7.2% and E4 x
    P1 x H9 at N20 6.8%, all below SPY200 in 2008-2023); none of the 400 E0 seed cells passed. Q2:
    the exit order survives drawdown matching (X1 4.9%, H1 4.8%, TP 4.4%, ST 4.3%, H9 4.1%, MN 4.0%,
    LB / CH 3.3%, MA 2.8%, PS 1.9%, RS 1.0%); fast exits were not shallower (MA -50%, PS -56% vs X1
    -41%). Q3: account w* 0.25-0.44 (60-cell medians 0.26-0.37; W1 lowest, P1 highest) vs SPY200 0.70,
    confirming the synthesis estimate; the full-period w* is set by 2008 (half-refit w* +0.17 for
    1993-2007, +0.01 for 2008-2023). M1 adds about 0.1 pp, P1 0.4-0.5 pp over random order at W2;
    entries stay at E0's level (E0 4.2-4.9%). At the user's goal, index-level trend following
    (SPY200 + T-bills) beat every stock-level trend account by 1.4-2.8 pp a year. Trials +0 (71,774).
    Record: docs/research/lab/2026-11-02_stage_o_results.md.

95. Stage P: market-regime gate on the stock account (user decision 2026-11-02 23:34 KST, card
    after Stage O, "reduce drawdown with a regime filter"; registered before any run). Question:
    Stage O showed the stock accounts lose to SPY200 + T-bill (6.8% at the 15% budget, w* 70%) only
    because their drawdowns (-40 to -52%, mostly 2008 and 2000-2002) leave 25-44% of capital usable;
    does gating on the market regime shallow the drawdown enough to raise the drawdown-matched return
    above SPY200 + T-bill (Q2), is the gain larger than same-share placebo regimes (Q1), and is there
    a candidate cell (Q3)? Since SPY200 is itself a one-rule regime strategy, the test also asks what
    stock-level trend following adds on the same gate, so "equal-weight universe x the same regime
    (A2)" is a fourth benchmark. Fixed: filter, entries (E1-E9, V1-V6, E0 5 seeds), the M1 account
    only, exits X1 and H1 (Stage O's best two, post hoc), settings N10/W2/P0 (comparison), N10 / N20
    / N50 x W2 x P1 (post hoc), same random orders, 20 bp (40 bp for the candidate condition), T-bill
    cash, no holdout. Regimes, the registered macro-block defaults, not tuned here: R1 SPY close >
    SMA200 (market_trend), R2 T10Y3M > 0 (curve_ok, t-1), R3 BAA10Y <= its 200-observation SMA
    (credit_calm, t-1), R4 VIX < 25 (vix_calm, t-1), R5 all four; state at close t applies to
    trades at the t+1 open. Actions: A1 block new entries while off; A2 = A1 plus sell every holding
    at the open after the regime turns off, cash (T-bill) while off, normal re-entry when on (the
    20-session ban kept). 10 gates + no gate. Placebos: per regime 20 circular shifts of its on/off
    series by >= 252 sessions (seeded), same actions, run at N10/W2/P0 (20 orders) and N20/W2/P1 with
    X1 and the 15 entries only. Metrics as 94 (w*, dd_cagr by period at the full-period w*, half
    refits, 28 three-year windows) plus time in market, switches, 2000-2002 and 2008 drawdowns.
    Verdicts: repro first (no-gate cells equal Stage O; an always-on regime equals no gate bit for
    bit, tested); "gate helps" per setting x exit x gate = system value (median over 15 entries) above
    no gate in the full period and both halves and above the 95th percentile of the 20 placebos of
    that regime x action (other settings borrow N20/W2/P1's placebo distribution, stated as an
    approximation), counted over the 8 setting x exit systems against Binomial(8, p0) q95 from
    placebo-vs-placebo; "goal-passing system" as 94 (beats SPY mix and SPY200 in all three judged
    periods), with "also beats EW x same regime" flagged separately; "candidate" = P1 setting x entry
    x exit x gate above both benchmarks in the three periods, window share >= 0.5 against both, >= 30
    trades, both exits, both at 40 bp, and the same entry x gate passing at an adjacent N
    (10-20-50); 2017-2023 reported, not gated; entry-specific vs system candidate by the same cell's
    E0; chance from the 5 E0 seeds, Binomial(15, p0) q95. Per-trade statistics (user rule
    2026-10-29) at N20/W2/P1 x X1: A2 truncates trades, so no gate vs each gate (histogram, bootstrap
    CI of the mean difference, Mann-Whitney, -20% / +50% shares), the share of p < 0.05 among gates
    next to the placebo share; A1 compares bought vs blocked signals. Trials +1,200 (10 x 4 x 15 x
    2; DSR N 72,974 for candidates). No change of thresholds or budget if nothing passes. Limits:
    the gain comes from two or three episodes, so the placebo comparison and the two-halves condition
    stand in for a test; R1 is the benchmark's own rule (the EW x regime benchmark separates the
    stock effect); A2 pays whipsaw costs; settings and exits post hoc; w* in-sample. Runner
    lab/regime_study.py (goal_study's tables, metrics and benchmarks; regimes from blocks /
    macro.series; replay_risk gains an optional forced-exit argument, default off and bit-identical;
    no engine change; results lab_crsp/stage_p_regime, aggregates docs/research/lab/2026-11-02_stage_p/,
    figures figures/stage_p_regime/). Design: docs/research/lab/2026-11-02_stage_p_design.md.
    Result (2026-11-03, run 2026-11-02 23:52 - 11-03 00:13 KST; runner 969ed5f): repro passed (the 128
    no-gate cells, 3,200 values, equal Stage O to 9.7e-17; in the dry run an always-on regime equalled
    no gate on all 624 curves). Window off shares: R1 31%, R2 10%, R3 44%, R4 19%, R5 64%. Medians
    over the 8 systems (dd_cagr 1993-2023, w*, plain MDD): no gate 5.2%, 0.39, -37%; A1: R1 6.4%,
    0.52, -28%; R2 5.0%; R3 6.1%, 0.55, -27%; R4 5.8%, 0.48, -32%; R5 6.5%, 0.58, -25% (2007-2009
    drawdown -36% -> -14 to -29% for R1/R3/R4/R5; plain CAGR kept at 9.1-9.4%); A2: 4.0-5.0%, time
    in market 36-89%, trade mean +24% -> +1 to +10% (big winners cut). Q1: "gate helps" (above no
    gate in all three periods and above the placebo q95) in 7 / 4 / 6 / 5 of 8 systems for R1 / R3 /
    R4 / R5 A1 against Binomial(8, p0) q95 = 2; R2 A1 and every A2 0. Q2: no goal-passing system;
    best N50 / W2 / P1 x H1 x R5 A1 6.95% (w* 0.66) above SPY200 + T-bill (6.8%) over 1993-2023 but
    5.6% vs 6.6% in 2008-2023; A1 systems beat EW x the same regime in 38 of 40. Q3: 21 of 1,200
    cells pass the per-cell test (R3 A1 8, R1 A1 5, R5 A1 5, R4 A1 2, R2 A2 1); both exits at 20 and
    40 bp only for N10 / P1 x E7 x R3 A1 (best cell, X1 9.1%, halves 10.1 / 8.2%, w* 0.68) and N20 /
    P1 x V1 x R3 A1, neither with a passing neighbour, so no candidate (no DSR); E0 seeds' cell pass
    rate 0-0.4 per setting x exit x gate. Same-gate E0 rises with the rules (4.9-5.5% -> 5.4-7.2%),
    so the gain is the account's, not the entries'. Per-trade tests (N20 / W2 / P1 x X1): A1 raises the
    trade mean (R5 +33.5% vs +24.4%, CI +5.7 to +12.4 pp) but placebo gates also reach p < 0.05
    (A1 5-70%, A2 85-100%), so the per-trade tests are reported, not used; A1's blocked signals were
    not uniformly worse (R1 / R4 blocked means +21 / +24% vs bought +17%, with more -20% losses).
    Trials +1,200 (about 72,974). Record: docs/research/lab/2026-11-02_stage_p_results.md.

96. Stage Q: large-cap universe on the regime-gated account (user decision 2026-11-03 01:40 KST,
    card after Stage P, "large-cap universe + A1"; registered before any run). Question: with the A1
    gate of 95 the stock account roughly matches SPY200 + T-bill over 1993-2023 but still trails it
    in 2008-2023 (best 5.6% vs 6.6%); the synthesis and the Stage H diagnosis attributed the
    2008-2023 gap to size (fills' median cap rank 467, SPY beta 0.72), an untested reading. Does
    restricting entries to signal-day cap rank <= 1,000 or <= 500 raise the 2008-2023
    drawdown-matched return (Q1), beyond day-matched random restrictions of the same count, give a
    goal-passing system (Q2) or a candidate (Q3)? Fixed: filter and M1 as 92-95 (M1 still the top
    30% of the 3,000 universe, not recomputed inside the band), entries E1-E9, V1-V6, E0 (5 seeds),
    exits X1 and H1, settings N10/W2/P0, N10 / N20 / N50 x W2 x P1, gates none, R1 / R3 / R4 / R5
    A1 (the four that beat placebos in 95; R2 and A2 dropped), same random orders, 20 bp (40 bp for
    candidates), T-bill cash, no holdout. Universes by the signal-day 21-day average cap rank
    (cap_rank): U3000 (all, = Stage P), U1000, U500 (Stage D's band edges, not tuned); entries only,
    holdings keep their exits. Pseudo restrictions: per band, 10 seeded day-matched random keeps of
    the same daily count among the M1-passing signals (as exclude_study.pseudo_mask), run at
    N10/W2/P0 (20 orders) and N20/W2/P1 with X1, gates none and R5 A1, 15 entries; other cells borrow
    N20/W2/P1 x X1's distribution for the same gate (approximation). Metrics as 94-95 plus fills'
    cap rank, SPY beta, positions and cash share. Benchmarks: SPY mix, SPY200 (94), and per band the
    top-N equal-weight universe + T-bill and that universe x the same regime (cash when off), each at
    its own w*. Verdicts: repro first (U3000 cells equal Stage P; an unbounded band equals U3000 bit
    for bit, tested); "large caps help" per setting x exit x gate x band = system value (median over
    15 entries) >= 0.5 pp above U3000 in 2008-2023, not more than 1.0 pp below in 1993-2007, and
    above the maximum of its 10 pseudo restrictions in 2008-2023, counted over the 8 systems against
    Binomial(8, p0) q95 from pseudo-vs-max-of-other-9; "goal-passing system" as 94-95, with "also
    beats top-N EW x same regime" flagged; "candidate" = P1 setting x entry x exit x gate x band
    above both benchmarks in 1993-2023 and both halves, window share >= 0.5 against both, >= 30
    trades, both exits, both at 40 bp, and the same entry x gate passing at an adjacent N
    (10-20-50) and at the other band (500-1,000); 2017-2023 reported, not gated; entry-specific vs
    system candidate by the same cell's E0; chance from the 5 E0 seeds, Binomial(15, p0) q95; DSR
    (N 74,174) and PSR for candidates only. Per-trade statistics at N20/W2/P1 x X1 x R5 A1: U3000
    vs U1000 vs U500 vs pseudo (histogram, bootstrap CI, Mann-Whitney, -20% / +50% shares, share of
    p < 0.05 next to pseudo-vs-pseudo). Trials +1,200 (2 bands x 5 gates x 4 settings x 15 entries
    x 2 exits). No change of band edges, regime thresholds or budget if nothing passes. This does not
    drop small caps from the research (user rule); U3000 stays the reference. Limits: fewer signals
    may leave slots empty (cash lowers drawdown mechanically; the pseudo restrictions match the
    count), M1 interacts with size, no cap weighting (W2 sizing kept), settings / exits / gates post
    hoc, w* in-sample, regime gains from two or three episodes, borrowed pseudo distributions, cells
    not independent. Runner lab/large_study.py (regime_study's tables, regimes, replay, metrics and
    benchmarks; entry mask from the base tables' cap_rank; no engine or replay_risk change; results
    lab_crsp/stage_q_large, aggregates docs/research/lab/2026-11-03_stage_q/, figures
    figures/stage_q_large/). Design: docs/research/lab/2026-11-03_stage_q_design.md.
    Result (2026-11-06, run 2026-11-06 20:17 - 20:37 KST; runner bf4692c): repro passed (the 640 U3000
    cells, 19,200 values, equal Stage P to 9.7e-17; in the dry run a rank-9,999 band equalled U3000 on
    all 1,248 curves). U1000 / U500 keep 58% / 31% of the M1 signals. Pre-run detail: N20 / W2 / P1 x
    X1 pseudo restrictions were run for all five gates (the "same gate" distribution the other cells
    borrow; not counted as trials). Q1: narrowing barely moves the system values - median change over
    the 40 systems in 2008-2023 +0.09 pp (U1000) / +0.19 pp (U500), range -1.0 to +1.1 pp, 1993-2007
    -0.36 / -0.31 pp; the fills' median cap rank falls 690 -> 430 -> 240 but SPY beta stays 0.46 ->
    0.46 -> 0.48 and positions / cash share are unchanged; "large caps help" in 1 of 80 (U500 x R3 A1
    x N10 / P1 x H1, +0.53 pp; Binomial q95 0 from 0 of 10 pseudo passes, so formally beyond chance
    but weak); pseudo medians sit within -0.5 to +0.2 pp of U3000. The size reading of the 2008-2023
    gap is not supported. Per trade (N20 / W2 / P1 x X1 x R5 A1) U500 beats its pooled pseudos (mean
    +37.6% vs +32.2%, CI +2.1 to +8.9 pp, p 0.001; pseudo vs pseudo 0 of 20 at p < 0.05) but not
    U3000 (+33.5%, p 0.70) - not transferred to the account. Q2: no goal-passing system (best
    narrowed 2008-2023 5.8%, N50 / P1 x X1 x R1 A1 x U1000, vs 6.6%); top-N EW + T-bill 4.2 / 4.5 /
    4.6%, best EW x regime 5.1% (U500 x R1); systems beat the band's EW x same gate in 116 of 120.
    Q3: cells passing 20 / 15 / 27 of 600 (U3000 / U1000 / U500; E7 6 / 9 / 10); four candidates,
    all one family: N10 and N20 / W2 / P1 x E7 (+DI cross) x R3 A1 x U1000 and U500, both exits at
    20 and 40 bp, entry-specific (beat E0 in both halves), dd_cagr 7.3-8.8% (halves 7.8-10.4 /
    6.8-8.9%, 2017-2023 6.8-10.2%); E0 seeds pass 4 of 400 narrowed seed cells (p0 0 in the
    candidates' cells); DSR (N 74,174) 0.999 for all eight cells but lenient here (every trial earns
    above T-bill: daily SR mean 0.058, sd 0.006); PSR against the SPY mix 0.50-0.85. Caveats recorded:
    the family is Stage P's post-hoc best cell; its U3000 cells are as high or higher (N10 x X1
    9.1%, N20 x H1 fails 2008-2023 at 6.2%, which is what failed the neighbour rule in 95), so the
    candidates come from the band neighbour (U500 is a subset of U1000), not from a size effect.
    Holdout not looked at (only when the user names a cell). Trials +1,200 (74,174). Record:
    docs/research/lab/2026-11-03_stage_q_results.md.

97. Holdout check of the Stage Q candidate family (user decision 2026-11-06 21:20 KST, card after
    Stage Q, "후보 보류 구간 1회 확인"; registered before the holdout is opened). The holdout (2024-01-01
    on) is looked at once, for this family only, and never again for it; nothing below is changed
    after the result. Cells: N10 and N20 / W2 / P1 x E7 (+DI(14) crosses above -DI(14), ADX(14) >= 20,
    first day) x R3 A1 (no new entries while the t-1 BAA10Y spread is above its 200-observation SMA)
    x U1000 and U500 (signal-day 21-day average cap rank), M1 exclusion, exits X1 (25% trailing) and
    H1 (X1 + ATR14 x 3), 20 bp, idle cash at the T-bill rate: 4 cells, 8 curves; the family's 4 U3000
    curves are reported, not judged. The CRSP panel ends in late 2024, so the holdout is 2024-01-02 to
    the panel's last date (about one year; recorded); stated before the run: one year has almost no
    power, a pass means "not inconsistent with the research period", a fail may be the 2017-2023
    structural pattern (mega-cap-led market, beta about 0.5) rather than proof of overfitting; 2024 is
    known to be a year with SPY above its 200-day line almost throughout (public index fact, no panel
    value seen). Fixed numbers: w* of each curve from the Stage Q goal table (1993-2023, column w; not
    refitted), baselines at their research w* (SPY200 0.70, SPY 0.25, top-3,000 EW 0.22); daily blend
    w x account + (1 - w) x T-bill as lab/target.py. Main view: the account continuing from 1993
    (2023's last close = 1); reference view: the same account started in cash on the first 2024
    session. Verdict: (1) repro before opening - the 8 + 4 curves rebuilt on signal tables extended
    to the panel end, cut at 2023-12-31, must equal Stage Q's 1993-2023 goal values to 1e-9 (signal
    rows before 2024 equal Stage L's except exit fields of trades open at the end of 2023); the repro
    step computes and prints nothing on dates >= 2024-01-01; if it fails, the holdout is not opened.
    (2) A curve passes if its blend's holdout return exceeds the SPY200 + T-bill blend's and its blend
    MDD >= -15%; (3) a cell passes if both exits pass; (4) the family passes the holdout if at least
    3 of the 4 cells pass, otherwise it does not ("beats only SPY + T-bill" noted separately); (5)
    calibration: per curve the 2024 excess (blend minus SPY200 blend, calendar return) as a
    percentile of its own 1994-2023 calendar-year excesses, and of the "similar years" (SPY above its
    200-day SMA on >= 95% of the year's sessions); a median percentile over the 8 curves below 5%, or
    any blend MDD below -15%, is reported as "worse than the research range"; (6) the CHARTER final
    Gate on the unblended account (return >= 0.80 x SPY, |MDD| <= 0.75 x |SPY MDD|) is reported, but
    the family verdict is (4) since 64 made drawdown-matched return the goal; (7) per trade on N20 /
    U1000 x X1: holdout entries vs the same curve's research trades (histogram, bootstrap CI,
    Mann-Whitney, -20% / +50% shares; open trades marked at the panel's last close), low power stated.
    40 bp reported. No trials added (no search). One-look guards: stages build -> repro -> holdout;
    holdout refuses to run without the repro pass file, if the user's main-clone
    lab_results/holdout.json already holds an evaluation named "D97 ...", or if the results folder
    has holdout_done.json; it records the 8 curves with research_log.record_holdout_evaluation in the
    main clone (--results-dir) and a copy in docs/research/lab/2026-11-06_holdout/holdout_record.json.
    Delisting exits apply only to series that end before the panel's last date. Runner
    lab/holdout_study.py (no engine or replay_risk change; tests), results lab_crsp/holdout_d97,
    aggregates docs/research/lab/2026-11-06_holdout/, figures figures/holdout_d97/. Design:
    docs/research/lab/2026-11-06_holdout_design.md.
    Postponed (user decision 2026-11-11 01:40 KST, after the 2026-11-10 review): not run yet; the
    holdout waits for 98. If fewer than 3 of the 4 cells stay candidates on the raw-price universe
    the holdout is cancelled unopened; otherwise it runs on the raw-price definitions with 98's
    tables as the repro target.
    Cancelled (2026-11-11, by 98's registered rule): on the raw-price universe only 2 of the 4 cells
    stay candidates (N20 / P1 x U1000 and U500; N10 x U1000 fails its H1 cell, 2008-2023 6.46% vs
    SPY200 + T-bill 6.56%, and N10 x U500 then loses its other-band neighbour), so the holdout is not
    opened for this family and stays unused. Looking at the two remaining cells would need a new
    decision.

98. Stage R: price and dollar-volume filters on raw prices (user decision 2026-11-11 01:40 KST:
    fix the review's holes first, starting with the first; registered before any run). Defect found
    in the 2026-11-10 review (docs/research/lab/2026-11-10_review.md): the hygiene screens h_price,
    h_liquidity, h_illiquid and the engine's min_price / min_dollar_volume read the total-return
    adjusted close (lab/crsp.adjust, anchored at the panel's last date), so "price >= $5" and "$1M
    dollar volume" on day t depend on splits and dividends after t: later heavy splitters (usually
    large winners) are excluded in the past, later reverse splitters pass. Every stage from C to Q
    used that universe. Questions: Q1 how many stock-days are wrongly excluded / included, when and
    in which cap band; Q2 were the wrongly excluded stock-days followed by higher returns; Q3 how
    much do the equal-weight baseline, random-entry accounts and the candidate family change on the
    corrected universe; Q4 does the Stage Q candidate family stay a candidate. Corrected basis
    ("raw"): raw_close = CRSP |PRC|, raw_volume = VOL, stored beside the panel (existing panel files
    untouched, CRSP data never in the repository); h_price raw_close < 5, h_liquidity 21-day mean of
    raw_close x raw_volume < $1M, Amihud |return| / (raw_close x raw_volume); indicators, ATR,
    signals and returns stay on adjusted prices (ratios); M1 / P1 definitions unchanged, recomputed
    on the corrected universe; cap_rank unchanged. The basis is an argument (default "adjusted" =
    bit-identical, tested; panels without raw_close unchanged); other dollar-level uses in the code
    are listed in the result memo, not changed here. Window 1993-02 to 2023-12; nothing on dates
    >= 2024-01-01 is computed or printed. Measured: (Q1) counts and shares by year, 5-year block,
    cap band and screen (descriptive; top-30 names table on Drive only); (Q2) forward 252-session
    total return of wrongly excluded (and wrongly included) stock-days minus the same day's mean of
    names passing both bases, yearly means, mean and t over the 31 years, median, share >= +100%;
    (Q3) on both bases: equal-weight universe index; unlimited-slot calendar-time portfolio
    (pick_study.calendar_weighted, 1% rule) of E0 (5 seeds; same draws on both bases by
    construction) and E7 x X1 / H1 with M1 - the main measure, no path dependence; slot accounts as
    Stage P / Q (N10 / W2 / P0 100 orders, N10 / N20 / N50 x W2 x P1; X1, H1; gates none and R3 A1;
    U3000 / U1000 / U500; E0 5 seeds and E7; 20 and 40 bp) with Stage O-Q metrics, single cells not
    trusted (path dependence), E0 medians over 40 curves with the seed spread as noise; per trade:
    signals new on the raw basis vs signals common to both (E0 pooled, E7; X1): histogram, bootstrap
    CI, Mann-Whitney, +50% / -20% shares, and the adjusted-only signals likewise. Verdict: (1) repro
    first - an E7 table rebuilt on basis "adjusted" equals the stored Stage L table and the
    adjusted-basis slot accounts equal Stage Q's goal table to 1e-9, else stop; (2) size = the
    largest absolute value over 1993-2023 and both halves of (a) EW index CAGR difference, (b)
    unlimited E0 CAGR difference (median of 5 seeds x 2 exits), (c) median difference of
    drawdown-matched return over the 40 slot-account E0 curves (no gate, U3000, 20 bp): "small" if
    all three < 0.2 pp (prior results kept and annotated), "large" if any >= 0.5 pp (the 15 entries'
    tables rebuilt and the core of Stages I, O, P, Q rerun, scope registered as a new decision),
    otherwise "medium" (tables rebuilt, Stages P and Q rerun); in every case the default basis
    becomes raw from the result PR on (raw is the correct definition, not the better-scoring one);
    (3) direction: signs of (a)-(c) and the Q2 t value, recorded against the review's inference;
    (4) relative verdicts: E7 minus E0 median per setting x exit on both bases, cells with the same
    sign in both halves counted; (5) candidates: the four cells re-judged with 96's candidate
    conditions on the raw basis (curve w* refitted in-sample as before, SPY / SPY200 benchmarks
    unchanged) - >= 3 passing: 97 proceeds on raw definitions; <= 2: 97 cancelled unopened; (6)
    reported only: 2008-2023 matched return of N20 / N50 x P1 x R3 A1 systems vs SPY200 + T-bill,
    SPY beta, 2017-2023 CAGR. No trials added (same cells, corrected data definition). Limits:
    bid/ask midpoints on no-trade days; Nasdaq volume before 2001 overstated on both bases; nominal
    $1M threshold and flat 20 bp cost untouched (later items of the review); slot-account
    differences carry path-dependence noise; 0.2 / 0.5 pp are practical, not statistical,
    thresholds (a fifth and a half of the 2008-2023 gap). Runner lab/basis_study.py (no change to
    engine or replay_risk arithmetic; one basis argument), results lab_crsp/stage_r_basis,
    aggregates docs/research/lab/2026-11-11_stage_r/, figures figures/stage_r_basis/. Design:
    docs/research/lab/2026-11-11_stage_r_design.md.
    Result (2026-11-11, run 01:59 - 02:25 KST; runner acfa500): repro passed before the raw run - the
    adjusted-basis eligible mask rebuilt with the new code equals the stored one (110,270,160 cells,
    0 differ), the rebuilt E7 x X1 / H1 and E0 x X1 / H1 tables (12) equal the stored Stage C v2 / H /
    J / I tables row for row, and the adjusted slot accounts equal Stage Q's goal table (96 cells,
    3,360 values, max diff 0; 40 bp 10 cells, 0). Raw series: |PRC| x SHROUT equals the panel's cap on
    36.0 million cells; raw price on 99.95% of listed cells. Q1 (1993-2023, hygiene universe): of 16.27
    million raw-passing stock-days 942,832 (5.8%, 121 a day) were wrongly excluded and 353,618 (2.2%)
    wrongly included; wrongly excluded 16.3% in 1993-97 falling to 0.8% in 2018-23 (top-500 14.6% in
    1993-97), wrongly included mostly ranks 1,001-3,000 (3.8%); screens of the wrongly excluded: price
    65%, dollar volume 45% (the dividend factor of the adjusted close, large in the 1990s), Amihud 1%.
    Q2 (forward 252 sessions, 1993-2022, 30 years): wrongly excluded minus both-pass +15.1 pp a year
    (t 6.1, 27 of 30 positive; median +16.6% vs +5.8%, >= +100% 8.0% vs 3.7%), wrongly included -22.3
    pp (t -7.0). Q3: (a) equal-weight CAGR +1.74 / +2.17 / +1.36 pp (1993-2023 / 1993-2007 /
    2008-2023; 10.16% -> 11.90%); (b) unlimited E0 median +0.56 / +1.00 / +0.14 pp; (c) slot E0 40
    curves, matched return +0.21 / +0.35 / +0.14 pp (seed sd 0.35-0.51 pp): size "large" (2.17 pp);
    direction all positive, as the review inferred. Relative: E7 - E0 same sign in both halves on
    both bases in 2 of the 8 registered cells (no gate, U3000; differences near 0), 22 of 24 under R3
    A1 (E7 above E0 1993-2023 in 23 of 24 on raw). Per trade (X1): signals new on raw beat common ones
    by +28.0 pp (E7, CI +26.3 to +29.7) and +28.4 pp (E0), +50% share 27% vs 15%; adjusted-only
    signals -15.8 / -16.2 pp, -20% share 39-40%; common signals' returns identical. Q4: 2 of 4
    candidate cells pass on raw (N20 x U1000, U500; entry-specific), so 97 is cancelled unopened;
    the adjusted basis reproduces Stage Q's 4. (6) R3 A1 x U3000 2008-2023 rises 0.1-0.5 pp, E0
    systems still 0.3-1.1 pp below SPY200 + T-bill (6.56%), beta 0.44-0.48 unchanged. Follow-up
    registered by the "large" verdict (15 entries' tables rebuilt, core of Stages I, O, P, Q rerun,
    scope as a new decision) not started. Default basis switched to raw (lab/crsp.DEFAULT_BASIS;
    LAB_PRICE_BASIS=adjusted reproduces Stages C-Q); the raw series are in the Drive panel folder.
    Other dollar-level uses listed in the memo, unchanged. Trials +0 (74,174). Record:
    docs/research/lab/2026-11-11_stage_r_results.md.

99. Stage S: the headline conclusions re-measured on the raw-price universe (follow-up fixed by
    98's "large" verdict; user decision 2026-11-11 01:40 KST: fix the review's holes first;
    registered before any run). Question: 98 re-measured only E7 and E0; do the five headline
    conclusions of Stages I, O, P, Q hold when all 15 entries, the regime gates with their placebos
    and the cap bands with their pseudo restrictions are rebuilt on the raw basis? No new rule,
    value or combination. Rebuilt on raw (lab/crsp.DEFAULT_BASIS): signal tables E1-E9, V1-V6 x X1
    / H1 (E7 and E0 tables from 98), M1 / P1 percentiles on the raw universe; regimes.parquet, seeds
    and random streams as before; 1993-02 to 2023-12, nothing from 2024 on computed. Measured: (A)
    regime_study's full grid (4 settings x 2 exits x 15 entries + E0 5 seeds x no gate and R1-R5 x
    A1 / A2, 20 placebo regimes per regime x action at the two registered settings, 20 bp, 40 bp
    for candidates); (B) large_study's full grid (U1000 / U500 x none, R1 / R3 / R4 / R5 A1, 10
    pseudo restrictions per band); (C) Stage O's core = the 8 no-gate systems judged by 94's goal
    metrics, plus the same 8 without M1; (D) Stage I's core = per entry the unlimited-slot account
    (calendar_weighted, M1, 1% rule, X1 / H1) against the 5 E0 seeds and the 8 no-gate U3000 systems
    against E0; (E) benchmarks: SPY mix and SPY200 unchanged, EW universe, top-N EW and EW x regime
    rebuilt on raw; (F) per trade, 15 entries x X1: signals new on raw / common / adjusted-only
    (per-entry table with bootstrap CI and Mann-Whitney, pooled histogram). Not rerun, with reason:
    the rest of Stage O's grid (16 other settings, H9 / ST, the 11-exit axis: 1.4-2.8 pp below
    SPY200 on the adjusted basis against a measured slot-account shift of +0.1 to +0.35 pp, and it
    would need 15 x 11 tables), Stage I's original grid (H1 / H9 x k, no M1), and the selection of
    M1 / P1 / exits / settings in Stages C-N (not re-selected). Verdicts: (1) repro first, else
    stop: on the adjusted basis the new path fed with the stored Stage L tables equals Stage P's
    and Stage Q's result tables (all entries, 20 bp and the stored 40 bp cells) to 1e-9; E2 and V3
    tables rebuilt on adjusted equal the stored ones; on raw the E7 / E0 cells equal 98's raw
    results (96 cells) to 1e-9. (2) Five conclusions, "holds" or "changed", the adjusted value
    computed with the same function on the stored results: K1 entries are not distinguishable from
    random buys - an entry is "above random" if its unlimited CAGR exceeds the maximum of the 5 E0
    seeds for both exits in both halves and its dd_cagr exceeds E0's in 1993-2023 and both halves in
    >= 6 of the 8 no-gate U3000 systems; changed if >= 2 of 15 (chance: each E0 seed judged against
    the other four); K2 no goal-passing system without a gate (94's definition on the 8 systems;
    changed if >= 1); K3 A1 gates beat placebo regimes and A2 does not (95's "gate helps" count
    over 8 systems against Binomial(8, p0) q95; changed if any of R1 / R3 / R4 / R5 A1 falls to
    chance or any A2 gate exceeds it); K4 no goal-passing system among the 120 gated / narrowed
    systems (4 settings x 2 exits x 5 gates x 3 bands; changed if >= 1); K5 narrowing to large caps
    leaves 2008-2023 unchanged (median over 40 systems of U1000 / U500 minus U3000, adjusted +0.09
    / +0.19 pp; changed if either >= +0.5 pp; 96's "large caps help" count reported). (3) All hold:
    the hygiene-filter hole is closed, the overview's numbers are replaced by the raw-basis ones,
    the stages not rerun (C-N, the rest of O) are labelled "adjusted-basis universe, slot-account
    effect +0.1 to +0.4 pp", next review item. Any changed: that conclusion is rewritten on the raw
    result and the wider grid behind it is rerun under a further decision before anything builds on
    it. Either way the raw-basis numbers become the record for O's core, P and Q (the correct
    definition, not the better-scoring one). (4) Candidates, descriptive: 95's (U3000) and 96's
    (bands) candidate conditions applied unchanged, entry-specific label, E0 seeds' pass rate, and
    for near misses the shortfall in pp (98 lost a cell by 0.10 pp, inside seed noise); no DSR /
    PSR (a second application of the conditions to the same sample is not evidence); the holdout
    stays closed - 97 is cancelled and a look needs a new user decision naming the cells. (5)
    Reported, not judged: systems beating the band's EW x same gate (116 of 120 on adjusted; EW
    rose 1.7 pp), M1 and P1 effects, the 2008-2023 gap with beta, EW and unlimited accounts on both
    bases. Trials +0 (74,174). Limits: M1 / P1 / exits / settings / regimes chosen on the adjusted
    universe and not re-selected; same 31-year sample; P1 cells are single paths (seed sd 0.35-0.51
    pp), so K1-K5 are judged on systems or counts and the candidate list stays noise-exposed; K1's
    6-of-8 and 2-of-15 and K5's 0.5 pp are practical thresholds, the 8 systems are not independent;
    other dollar-level uses of the adjusted close unchanged (the accounts use P0 / P1 only); flat 20
    bp. Runner lab/rebase_study.py (basis_study's table building widened to 15 entries;
    regime_study / large_study / goal_study functions called unchanged; no engine or replay_risk
    change; stages repro -> tables -> accounts -> report), results lab_crsp/stage_s_raw,
    aggregates docs/research/lab/2026-11-11_stage_s/, figures figures/stage_s_raw/. Design:
    docs/research/lab/2026-11-11_stage_s_design.md.
    Result (2026-11-11, run 02:58 - 04:21 KST; runner 8352507): repro passed before the raw run - (a)
    the stored Stage L tables through the new path equal Stage P's goal table (7,408 cells, 222,240
    values, max diff 4.4e-16) and Stage Q's (4,020 cells, 136,680 values, 3.6e-15), their 40 bp cells
    (6 + 14, same sets, diff 0) and benchmark tables; (b) E2 and V3 x X1 / H1 rebuilt on adjusted equal
    the stored tables row for row; (c) the raw eligible mask equals Stage R's (110,270,160 cells, 0
    differ) and the E7 / E0 accounts equal Stage R's raw results (192 cells = 96 x 20 / 40 bp, diff 0);
    in the full raw run the E7 / E0 cells again equal Stage R (max 9.7e-17). Pre-run details: K1 (a)
    per exit x half above the largest E0 seed, (b) all three periods above E0's table row, chance =
    each seed against the other four; K3 "falls to chance" = helps <= q95; near miss = fails only the
    matched-return comparisons by <= 0.5 pp; bundle C via goal_study.run_job keeping the 4 settings.
    The 13 rebuilt entries' tables grew 1-5% (E9 shrank 0.4%); M1 passes 70.7% of 3,756,640 signals.
    All five conclusions hold (raw vs adjusted): K1 entries above random 0 / 15 vs 0 / 15 (part (a)
    only E9 on both bases, margin +0.09 pp raw; part (b) >= 6 of 8 only E7 and V6 raw, V4 and V6
    adjusted; E0 seeds 0 / 5 on both); K2 goal-passing no-gate systems 0 / 8 vs 0 / 8 (median 5.49% vs
    5.19%, best 5.79% vs 5.43%; without M1 also 0); K3 "gate helps" R1 / R3 / R4 / R5 A1 6 / 5 / 4 / 5
    vs 7 / 4 / 6 / 5 against q95 2, every A2 0, R2 A1 0; K4 goal-passing 0 / 120 vs 0 / 120 (16 vs 4
    beat SPY200 + T-bill over 1993-2023, none in 2008-2023; best 2008-2023 5.99% vs 5.77% against
    6.56%); K5 median 2008-2023 change over 40 systems U1000 +0.02 vs +0.09 pp, U500 +0.08 vs +0.19
    pp, "large caps help" 0 vs 1 of 80. Over the 2,520 cells (15 entries, P grid at U3000 and Q's
    narrowed bands) raw minus adjusted is +0.18 / +0.30 / +0.04 pp (1993-2023 / 1993-2007 /
    2008-2023); A1 system medians R1 6.55%, R3 6.68%, R5 6.70% (adjusted 6.38 / 6.12 / 6.48%); all 96
    A1 systems stay below SPY200 + T-bill in 2008-2023 (median gap -1.71 pp, beta 0.46). Candidates
    (descriptive): 95's conditions none (29 passing U3000 cells; N20 x V1 x R3 A1 passes both exits
    at 20 and 40 bp but has no passing neighbour), 96's conditions the same 2 cells as 98 (N20 / W2 /
    P1 x E7 x R3 A1 x U1000 and U500, entry-specific); N10 x E7 x R3 A1 x U1000 again misses by 0.10 pp
    (H1, 2008-2023); 70 cells miss by <= 0.5 pp, 68 of them on SPY200's 2008-2023; E0 seeds pass 10 /
    400 (U3000) and 8 / 400 (bands); no DSR / PSR, holdout closed. Reported: EW + T-bill 4.87 / 6.53 /
    3.34% (adjusted 4.41 / 5.98 / 2.96%); systems beating the band's EW x same gate 111 of 120 (116);
    M1 effect median +0.17 pp (+0.05); P1 - P0 at N10 median +0.10 pp (+0.19); unlimited accounts +0.54
    pp CAGR (40 curves, median). Per trade (15 entries x X1): new-on-raw signals +42.4% vs common
    +14.2% (+28.1 pp, CI +27.7 to +28.6), +50% share 27.9% vs 14.7%; per entry +25.1 to +33.0 pp
    against +27.0 to +29.7 pp for the 5 E0 seeds (every p < 0.001, so p values separate nothing);
    adjusted-only -1.6% (-15.8 pp). Per 99 (3): the hygiene-filter hole is closed, the overview's
    O-core / P / Q numbers are now the raw-basis ones and Stages C-N and the rest of O are labelled
    adjusted-basis; next review item is the user's call. Trials +0 (74,174). Record:
    docs/research/lab/2026-11-11_stage_s_results.md.

100. Stage T: the trading-cost assumption (next hole of the 2026-11-10 review; user decision
    2026-11-11 01:40 KST: fix the review's holes first; which hole next was put to the user on a
    card at 04:40 KST and the recommended one is worked on meanwhile; registered before any run).
    Every account so far paid a flat 20 bp one way (40 bp only in the candidate conditions) in
    every year and for every size, and the SPY200 benchmark paid nothing on its switches
    (goal_study.bench_curves). Flat 20 bp may be too low for the 1990s and small / low-priced
    names (1/8 and 1/16 dollar ticks before 2001) - the half where the stock systems lead - and
    too high for recent large caps, where they trail; the candidate margins (0.1-0.5 pp) are of
    the size a 10 bp error could move. Questions: how far and in which direction is 20 bp off (era
    x size x price); how much the drawdown-matched return moves under a measured cost; are K1-K5
    (99's definitions) robust to the cost assumption, at zero cost and at twice the measured cost.
    No new rule, value or combination: Stage S's raw-basis tables and grids, only the cost changes.
    Measurement: EDGE effective-spread estimator (Ardia, Guidotti & Kroencke 2024, JFE 161, 103916,
    doi:10.1016/j.jfineco.2024.103916; the authors' reference implementation, MIT, copied with
    attribution to lab/edge_spread.py; abstract, README and code read, the paper's tables not) on
    the panel's adjusted OHLC per stock x calendar quarter (>= 40 complete days, sign=True), 1993-01
    to 2023-12; q = sign(s) * s^2 pooled by cell = year x cap-rank bucket (1-500, 501-1000,
    1001-2000, 2001-3000, beyond) x raw-price bucket (< 5, 5-10, 10-20, 20-50, >= 50 dollars),
    stock-quarters assigned by their median rank and median raw close; cell spread S = sqrt(max(
    mean q, 0)) (truncated at the cell, not per stock, to avoid the small-spread upward bias);
    cells under 100 stock-quarters fall back to year x cap bucket, then era (1993-2000 / 2001-2007
    / 2008-2023) x cap bucket; one-way cost = S / 2, floor 1 bp, cap 500 bp; a fill at day t's open
    uses t's year, t-1's cap rank and t-1's raw close. No commission, no market impact. Cost
    models: T0 flat 20 bp with the benchmarks as before (repro); TZ zero for everything (the bound
    most favourable to the systems: what holds at TZ holds under any cost); T1 measured cell costs,
    SPY200 paying SPY's cell on each switch, top-N EW paying member cells on membership changes
    and the members' mean cell cost on regime switches, the universe EW left costless as before
    (primary); T2 = 2 x T1 (opening-fill spreads, estimator error). Rerun per model TZ / T1 / T2,
    with Stage S's tables, base table, regimes, seeds and random streams: (A) regime_study's full
    grid, (B) large_study's full grid, (C) the 8 no-gate systems with and without M1, (D) the
    unlimited accounts, (E) the benchmarks; 1993-02 to 2023-12, nothing from 2024 on; no per-trade
    bundle (no new signals) but the cost actually paid (fill-value-weighted one-way bp) by setting
    x band x era. Verdicts: (1) repro first, else stop: T0 through the new path equals Stage S's
    raw result tables to 1e-9 and the scalar-cost path of replay_risk / calendar_weighted /
    top_n_ew / ew_regime is bit-identical (test). (2) Measurement gate before T1 / T2 accounts:
    (a) with price pooled, the 1-500 bucket below the 2001-3000 bucket in every year and the three
    era means strictly ordered 1-500 < 501-1000 < 1001-2000 < 2001-3000; (b) every cap bucket's
    1993-2000 mean above its 2008-2023 mean; if either fails only TZ and the cost table are
    reported. Cross-checks reported, not judged: closing quoted half-spread if the source files
    carry BID / ASK, half-tick / price before 2001, the authors' published CRSP monthly estimates
    (doi:10.7910/DVN/YAY4H6) if they can be fetched. (3) Size of the 20 bp error: median T1 - T0
    drawdown-matched return over (i) the 8 no-gate systems and (ii) the 96 A1 systems in 1993-2023,
    1993-2007, 2008-2023; "large" if any |median| >= 0.5 pp (98's boundary), else "small". (4) K1-K5
    with 99's definitions and "changed" conditions against the same model's benchmarks; primary T1;
    per conclusion "robust to cost" if it holds under TZ, T1 and T2, "holds, sensitive to the cost
    level" if it holds under T1 but changes under TZ or T2, "changed" if it changes under T1. (5)
    Three numbers apart: the count of the 96 A1 systems above SPY200 + T-bill in 2008-2023 per
    model - if >= 10 under TZ the 2008-2023 gap is recorded as depending on the cost assumption and
    measuring recent large-cap costs better becomes the next item; the same count for 1993-2007 and
    1993-2023 under T0 / T1 / T2 (reported); K5's narrowing effect per model (reported). (6)
    Candidates, descriptive: 96's conditions with T1 / T2 in place of 20 / 40 bp; holdout closed,
    no DSR / PSR. (7) All of K1-K5 hold under T1: the cost hole is closed and the overview gets
    one line on cost robustness; whether the judgement cost changes from 20 bp to the measured one
    is a change of criteria and goes to the user - until then the headline numbers stay at 20 bp
    with T1 alongside. Any changed: that conclusion is rewritten with both numbers and the user is
    told. Predictions written down first: one-way 1993-2000 10-30 bp (1-500) and 60-150 bp
    (2001-3000), 2010-2023 <= 5 bp and 10-30 bp; cost paid by the accounts 30-70 bp in 1993-2000
    and 5-15 bp after 2010; T1 - T0 -0.2 to -0.8 pp in 1993-2007 and 0 to +0.3 pp in 2008-2023;
    K1-K5 hold; at most 3 of 96 above the benchmark in 2008-2023 under TZ. Trials +0 (74,174).
    Limits: the estimator cannot resolve very small spreads (recent large caps, roughly below 5-10
    bp at the cell level; hence TZ as the bound); the cell value is a root mean square and leans to
    the wider names in a cell, so T1 is slightly unfavourable to P1 / M1 accounts; fills are at the
    open, where spreads are wider than the daily average (T2 covers that direction); no commission
    or impact (Stage D: orders small against dollar volume at 0.1-1 M dollar accounts); M1 / P1 /
    exits / settings chosen at 20 bp and not re-selected; same 31-year sample. Runner
    lab/cost_study.py (stages repro -> measure -> accounts -> report), results
    lab_crsp/stage_t_cost, aggregates docs/research/lab/2026-11-11_stage_t/ (cell cost table
    included: aggregates, not source data), figures figures/stage_t_cost/. Design:
    docs/research/lab/2026-11-11_stage_t_design.md.
    Result (2026-11-11, run 05:06 - 06:21 KST; runner 015767e): repro passed - T0 through the lookup path
    (constant 20 / 40 bp tables, SPY200 costless) equals Stage S's raw tables with max diff 0 (P 7,408
    cells / 222,240 values, Q 4,020 / 136,680, 40 bp 4 + 14 cells as the same set, O core 960, unlimited
    40, benchmarks 8 + 18 rows) and gives the same K1-K5; with a number replay_risk / calendar_weighted /
    top_n_ew / ew_regime are bit-identical to the previous commit's code (tested). Measurement: 522,515
    stock-quarters (25% with negative s); cells 555 own, 375 year x cap fallback, none at era level. The
    source files carry no BID / ASK columns (cross-check 1 not done; BIDLO / ASKHI are the day's low /
    high); cross-check 3 not done (data download awaiting the user's permission). One-way cost, era mean
    of the price-pooled yearly values, 1-500 / 501-1000 / 1001-2000 / 2001-3000: 1993-2000 17.7 / 36.0 /
    69.1 / 126.8 bp, 2001-2007 21.2 / 19.4 / 36.8 / 72.7, 2008-2023 15.0 / 16.2 / 27.5 / 73.9 (2010-2023:
    1-500 11.2, 2001-3000 65.0). Check (a) FAILED: every year 1-500 < 2001-3000 held, but in 2001-2007
    1-500 > 501-1000 (pooled over the era too: 22.0 vs 21.5); (b) passed. The two large-cap buckets swing
    from 0 (mean q <= 0: 2006, 2017, 2019, 2021, 2023) to 49-55 bp (2008) with the market's volatility;
    against half-tick / price before 2001 the estimate is below the physical minimum in 4 of 52 groups,
    all within the top 1,000 (1/8 era, 1-500 x >= $50: 0 vs 9.5 bp), and 1.3-11x the half tick for
    small caps. Per verdict 2, T1 / T2 accounts were not run; only TZ. Verdicts 3, 4's combined label,
    5's T1 / T2 numbers, 6 (candidates) and the paid-cost table were therefore not judged. TZ (zero cost
    for accounts and benchmarks): 2,520 cells rise by a median +0.21 / +0.22 / +0.19 pp (1993-2023 /
    1993-2007 / 2008-2023); 8 no-gate systems +0.20 / +0.19 / +0.18 pp, 96 A1 systems +0.18 / +0.18 /
    +0.16 pp, the A2 systems about +1.1 pp. A1 systems above SPY200 + T-bill: 2008-2023 0 / 96 under T0
    and TZ (best 5.99% -> 6.24% vs 6.56%; below the 10 of verdict 5, so the 2008-2023 gap does not depend
    on the cost assumption), 1993-2007 86 -> 93, 1993-2023 16 -> 29. K under TZ: K1 holds (0 / 15, E0
    seeds 0 / 5), K2 holds (0 / 8, best 5.98%), K4 holds (0 / 120), K5 holds (U1000 -0.01, U500 +0.03 pp);
    K3 CHANGED - the A1 gates still beat their placebos (R1 / R3 / R4 / R5 helps 6 / 6 / 5 / 5, q95 2) but
    R1 A2 (2, q95 0) and R4 A2 (4, q95 2) exceed chance, and R4 A2's system median (6.20%) passes R4 A1's
    (5.94%): dropping A2 rests on the 20 bp assumption. Under T0 all five hold (= Stage S). Because K2 and
    K4 hold at zero cost, "no goal-passing system" holds under any cost model; K1 / K3 / K5 compare two
    accounts and TZ is no bound for them. Reported: systems beating the band's EW x same gate 111 -> 92
    of 120 (the EW x regime benchmarks paid 20 bp per switch: EW x R3 5.66% -> 6.86%). Predictions: one-
    way 1993-2000 within range (17.7, 126.8 bp), 2010-2023 both above (11.2 vs <= 5, 65.0 vs 10-30 bp),
    TZ 2008-2023 count within (0 <= 3), K1-K5 holding not met at TZ (K3), the rest not measured. The
    cost hole stays open; the next step (another large-cap measure, e.g. the authors' CRSP estimates; a
    small-cap-only cost model; or stopping the cost axis) and whether to revisit A2 are the user's call.
    The judgement cost stays 20 bp. Trials +0 (74,174); no holdout, no DSR / PSR. Record:
    docs/research/lab/2026-11-11_stage_t_results.md.

101. Stage U: the chance rate of the candidate procedure (user decision 2026-11-11 12:12 KST on
    the card "next direction after the cost check": measure how often chance passes the candidate
    conditions; registered before any run). 95's and 96's candidate conditions left two cells on
    the raw universe (E7 x R3 A1 x N20 / W2 / P1 x U1000 and U500), found by scanning 15 entries on
    an account structure whose random-entry cells already pass 2% of the time (5 seeds), with 70
    cells missing by <= 0.5 pp; how often the whole procedure yields a candidate with no entry
    information was never measured, and the holdout should not be spent on what chance produces.
    Questions: the probability p that one random entry yields a candidate (95's or 96's
    conditions), and P = 1 - (1 - p)^15 that a world of 15 random entries yields at least one. No
    new rule, value or combination: Stage S's conditions, accounts, gates, bands, benchmarks and
    costs, with random entries in the entry slot. Measured: 1,000 random entries = blocks.g_random
    (1% of stock-days) with seeds 1001-2000, one seed one entry; per seed the X1 / H1 signal
    tables on the raw universe and the M1 / P1 base rows by the same functions; per seed the 120
    cells the conditions read (3 P1 settings x 2 exits x [U3000 x R1-R5 x A1 / A2 + U1000 / U500 x
    none, R1 / R3 / R4 / R5 A1]) at 20 bp and, for cells passing at 20 bp, at 40 bp as in the
    registered procedure; regime_study.candidates and large_study.candidates applied unchanged,
    the entry-specific label against the same E0 row (seeds 1-5); 1993-02 to 2023-12, nothing from
    2024 on. Verdicts: (1) repro first, else stop: (a) seeds 1-5 rebuilt through the new table
    path equal the stored raw E0 tables row for row; (b) the 15 real entries through this
    runner's candidate path give Stage S's candidate tables (cell flags and the 2 candidates). (2)
    Primary: p-hat = share of the 1,000 seeds with at least one candidate by either route, P-hat =
    1 - (1 - p-hat)^15, one-sided 95% Clopper-Pearson limits of p carried through the same
    formula; lower limit of P >= 10% -> "explained by chance" (the present candidates are not
    evidence); upper limit of P < 10% -> "hard to attribute to chance"; otherwise "not separated"
    with the estimate and interval (at 1,000 seeds: <= 2 candidate seeds -> hard to attribute, >=
    13 -> explained; the 10% boundary is what the sample budget can reach, 5% would need thousands
    of seeds). (3) Reported, not judged: p-hat per route and with the entry-specific label; over
    10,000 worlds of 15 seeds drawn from the 1,000 the distribution of candidate entries and
    candidate cells against the observed 1 entry / 2 cells; a continuous measure - per entry the
    candidate margin (the minimum over the cells a candidate needs of dd_cagr minus the binding
    benchmark over the three periods, maximised over families) and the place of the real 15's
    maximum in the distribution of world maxima (maxT p value); E7's values at its candidate and
    neighbouring cells as percentiles of the 1,000 (post-hoc cells, descriptive); per-cell pass
    rates from 1,000 seeds and whether Stage P's / Q's "beyond chance" flags set with 5 seeds
    stand. (4) "Explained": the two cells are recorded as no basis for a holdout look and a
    stricter candidate rule is a new decision; "hard to attribute": the user is asked whether to
    look at the two cells in the holdout once (a new decision naming the cells); "not separated":
    the estimate goes to the user. The holdout stays closed in this stage either way; no DSR /
    PSR. Predictions written down first: p-hat 0.5-3%, P-hat 7-37%, verdict "not separated" or
    "explained"; candidate seeds mostly on 96's route and at R3 / R5 A1; E7's candidate cells at
    the 90th-99th percentile of the random distribution. Trials +0 (random entries are a null,
    74,174). Limits: the 15 real entries overlap and are not independent, so P counted over 15
    independent random entries gives chance more tries than reality (conservative for "hard to
    attribute", slightly generous to "explained"); the null draws 1% evenly over days whereas real
    entries cluster in rising markets, and a same-day-same-count null (which would also absorb
    that timing) is not run; settings, M1, P1, gates and exits were chosen on the same 31 years,
    so only the scan over entries is calibrated, not the selection of the structure; flat 20 / 40
    bp (100 left the cost measurement open). Runner lab/null_study.py (stages repro -> tables ->
    accounts -> report; table building timed on 20 seeds first and stopped if the whole would
    exceed 20 hours at night speed), results lab_crsp/stage_u_null (per-seed result tables; signal
    tables in the temp folder only), aggregates docs/research/lab/2026-11-11_stage_u/, figures
    figures/stage_u_null/. Design: docs/research/lab/2026-11-11_stage_u_design.md.
    Result (2026-11-11, run 12:34 - 17:55 KST, report 20:05; runner 9e47005, merged in #131): repro passed -
    (a) seeds 1-5 rebuilt through the new table path equal the stored raw E0 tables row for row (10 tables,
    return diff 0), their base rows equal Stage S's base, and their 120 cells per seed (20 bp) equal Stage
    S's E0 rows per seed (P 300 cells, max diff 8.9e-16; Q 300, 7.1e-15); (b) the 15 real entries through
    this runner's unit path equal Stage S's 20 bp cells (P 900 / Q 900, 7.1e-15) and 40 bp cells (P 4 / Q
    14, same sets), and through the candidate path the cell flags (1,800 rows) and candidate tables (900
    rows) differ nowhere; the candidates are exactly the 2 cells. Pre-run details in lab/null_study.py
    (margin on 20 bp cells only; worlds drawn with rng [101, 1]; percentile ties half). Primary verdict
    "explained by chance": 42 of 1,000 random-entry rules (seeds 1001-2000) produce a candidate by either
    route, p-hat 4.2% (one-sided 95% Clopper-Pearson 3.2% / 5.4%), P-hat = 1 - (1 - p)^15 = 47.5% (limits
    38.7% / 56.5%), lower limit far above the 10% boundary. Reported: route 95 38 seeds (P-hat 44.1%),
    route 96 7 (P-hat 10.0%, limits 4.8% / 18.0%, "not separated" if read alone - not judged), both 3,
    entry-specific label 35 (3.5%); candidate rows by gate R5 A1 49, R3 A1 34, R1 A1 3, R4 A1 2. Over
    10,000 worlds of 15 seeds: 0 candidate rules 52.9%, 1 34.6%, 2 10.4%, >= 3 2.1%; >= the observed 1
    rule 47.1%, >= the observed 2 cells 43.7%. Candidate margin (min of dd_cagr - binding gated benchmark
    over the needed 20 bp cells, best family): E7 +0.52 pp, 98.8th percentile of the 1,000 rules, but the
    15-rule maximum reaches it in 16.6% of worlds (maxT p = 0.166). E7's candidate cells (N20 x R3 A1 x
    U1000 / U500 x X1 / H1, three periods) sit at a median 99.5th percentile of the random rules at the
    same cells (post-hoc cells, descriptive). Per-cell random pass rates (20 bp): mean 3.7%, U3000 R3 A1
    11-19%, R5 A1 4-15%, A2 and no-gate narrowed cells 0-0.8%; with these as p0, Stage S's raw "beyond
    chance" flags over the 120 P1 cells fall from 33 to 3 (none new; every E7 cell drops). Post-hoc,
    not judged: by passing-cell count E7 (22 of 120) is at the 99.85th percentile and a 15-rule world's
    maximum reaches 22 in 3.0% of worlds. Predictions: p-hat (0.5-3%) and P-hat (7-37%) both exceeded,
    verdict within the predicted pair, candidate seeds mostly on route 95 not 96 (7 of 42 with route 96),
    gates R3 / R5 A1 met (94%), E7 cells' median percentile 99.5 just above 90-99. Per verdict 4 the two
    cells are recorded as no basis for a holdout look; a stricter candidate rule (or stopping the entry
    search) is a new decision for the user. Holdout closed, no DSR / PSR, trials +0 (74,174). Table
    workers 4 (about 22 GB each), not 6. Record: docs/research/lab/2026-11-11_stage_u_results.md.

102. Redesign round 1, H-D (user approval 2026-12-16 03:39 KST, "진행"): the trend lab's goal is restated by the
    user as extra return in individual stocks not explained by market exposure or costs; canned timing rules
    are comparators only. First hypothesis H-D: within the top 20% by residual momentum (36 monthly returns on
    the equal-weight market and the point-in-time 2-digit SIC industry), the top 25% by D (t-like mean of the
    daily residual on the 20% weakest industry days, window t-251..t-21) against 1,000 matched random accounts
    drawn from the rest of the pool (industry, momentum, idiosyncratic volatility, beta, size, dollar volume).
    Monthly, equal weight, Stage T cost table x1 / x1.5 / x2, 1994-01..2023-12, raw-price universe. One grade
    in a fixed order (no verdict / more risk / no pass / pass / weak evidence), thresholds fixed before the
    run: match >= 70%, median net CAGR difference >= 2.0 pp and > 0 at cost x1.5, >= 950 of 1,000 paths above
    zero and both halves above zero; pre-return overlap gate |Spearman| <= 0.70 against six older features.
    Specified with ChatGPT's review (Drive folder, G1-G29) and frozen in
    docs/research/lab/2026-12-16_hd_design.md before any return was computed; one main run, no variants
    after a failure. Code lab/hd_core.py, lab/hd_study.py; run in Colab (colab/hd_study.ipynb). Not counted
    in the trial log (outside the app). Result (one main run in Colab, 2026-12-16; a first attempt stopped on a
    shape error before any return was computed, fixed in f483614 with spec and thresholds unchanged): grade
    "pass". Overlap gate max |Spearman| 0.055; match 87.4%; median net CAGR difference +3.63 pp (before costs
    +3.13, x1.5 +3.86, x2 +4.08; the control turns over 18% more, so the cost check is weak here); 1,000 of
    1,000 paths above zero; halves +3.63 / +3.68 pp; volatility ratio 1.00, MDD 4.6 pp shallower, beta
    difference -0.02; bootstrap 5-95% +1.8..+4.9 pp, monthly t 3.7, ahead in 23 of 30 years. Not a
    market-beating account: H-D full account net 11.0% / MDD -57% (gross 15.8%) vs SPY 10.0% and the
    equal-weight universe 11.8% (both without costs); 2009-2023 H-D(p) 9.1% vs SPY 13.9%. Caveats: in-sample
    1994-2023, no independent check yet, three months with an unexplained jump in the eligible-with-scores
    count, sensitivities and the 2024 line not run. No variants are chosen from this result. Record:
    docs/research/lab/2026-12-16_hd_results.md.

    Audit 2026-12-17 (`lab/hd_audit.py`, memo `docs/research/lab/2026-12-17_hd_audit.md`): ChatGPT's review found three
    defects in `hd_core.simulate` (return over a price gap dropped, series end judged from the array, cash overspent)
    and three panel issues; all confirmed in code. Recomputed with an independent share ledger on the same selections
    and seeds, thresholds unchanged: grade stays '통과' (median gap +3.61 pp vs +3.63 published; +3.63 without trades on
    no-volume days; +3.67 with last year's cost table; 1,000/1,000 each). Account levels fall by about 0.2 pp (H-D full
    10.99 → 10.74 %) because three dates without any price made the registered simulator zero every holding's return
    on the next day. The same dates switch the 21-day dollar-volume hygiene filter off for 21 trading days in
    `eligible_daily` (shared by Stages C–U; not fixed here). The published record is kept; `hd_core.simulate` is not
    changed so that it still reproduces it. Open: which calculation to quote, whether to rebuild the eligible list.

## Open decisions

- final trend-filter definition;
- first non-score signal families exposed in the web strategy builder;
- Phase B entry families;
- Phase B initial-stop families;
- Phase B trailing-exit families;
- exact research and final evaluation-profile defaults;
- result-retention limits and external artifact storage;
- position-sizing and concentration-control design;
- point-in-time universe remediation.

103. H-D follow-up (user go-ahead 2026-12-18 16:06 KST, slot decision 16:11 KST): does the H-D result hold at the
    user's order size (1 to 10 million won per stock) and under other trading filters? Same 1994-2023 sample, so
    a condition check and not new validation evidence; signals, calipers, seeds and grade thresholds are the
    registered ones. Spec agreed with ChatGPT's review (G54-G89) and frozen in
    docs/research/lab/2026-12-18_hd_followup_design.md before any return was computed. Steps: F0-0 reproduces the
    audit ledger's +3.6116 pp from the stored list (else stop); F0-1 repairs the eligible list (a date without
    prices no longer switches the 21-day dollar-volume filter off; fewer than 15 priced days fail) and must keep
    grade "pass" within 0.5 pp (else stop); F0-2..F0-4 move to a fixed-slot ledger (L dollars per stock, whole
    shares at the raw price, fills capped at p x ADV21, fees on top, external flows, time-weighted return;
    lab/hd_ledger.py); F1 lowers only the price floor ($3, $1); F2 replaces only the $1M floor by order / ADV21
    <= p (L 690 / 6,900 dollars x p 0.5% / 1.0%), each with the market and industry means fixed (stage 1) and
    recomputed (stage 2). Two matchings, the registered one (R) and "keep the pair" (K); a cell passes only if
    both pass. Every account has as many slots as there are H-D picks before matching and an unmatched slot is
    L of cash on both sides (user decision). Feasibility: unfilled order value U1 <= 5% on each side and a gap
    <= 2 pp, else the grade is withheld. Filter effect: more than 1.0 pp against F0-4 with the same sign in both
    halves. No best-cell picking, no variants from the result, 2024 holdout closed. Runner lab/hd_follow.py,
    Colab colab/hd_follow.ipynb, results on Drive lab_crsp/hd_follow. Not counted in the trial log.
   - 실행 중 정정(2026-12-18, 사용자 결정): P1의 목록 재계산 점검이 저장본에 없는 2024년 행까지 비교해 멈췄다(차이 560,151칸 전부 2024년, 1991–2023년 0칸). 비교를 저장본 기간(–2023-12)으로 한정하고 그 안의 양방향 차이 · 빠진 날짜 · 종목을 모두 센다. 문턱과 다른 중단 조건은 그대로, 2024년은 보류. F0-0 +3.6116%p 재현, F0-1 +3.951%p '정정 후 유지'. 상세는 설계 메모의 '실행 중 정정'.
   - 결과(2026-12-21, 메모 2026-12-21_hd_followup_results.md): 점검을 기간에 맞춘 뒤 차이 0칸으로 통과. 실제 돈 장부 기준 줄(F0-4) +3.81(100만 원) · +3.86 – +3.90%p(1,000만 원), 짝 유지 +3.87 – +3.95, 31칸 모두 미체결 1% 미만. 주가 하한 $3 구분 안 됨, $1 2단계 +1.94 / +1.80 통과 아님, 거래대금 하한 완화는 100만 원 주문에서 약 −1%p(통과), 1,000만 원 주문 구분 안 됨. '커짐' 0 / 24칸 → 기준 필터 $5 · $100만을 바꿀 근거 없음(최적이라는 뜻 아님, ChatGPT 검토 G90–G94로 해석 문장을 좁힘). 새 증거 아님(같은 표본), 시험 횟수 +0, 2024년 보류.

104. Control-account table (redesign round 1, R8 5-A; user go-ahead 2026-12-21 01:41 KST for the code and the
    reproduction check): what a plain account earned after costs in the same ledger and cost table, and whether
    leaving out the top 30% of idiosyncratic volatility (`screens._ivol`, ranked inside the eligible list)
    changes it. Same 1994-2023 sample and a rule already seen in Stage M, so a condition check and not new
    validation evidence; not counted in the trial log; no 2024 prices. Spec agreed with ChatGPT's review
    (G95-G111) and frozen in docs/research/lab/2026-12-21_hd_base_design.md before any return was computed.
    Lines: a SPY held; b/b' cap-weighted and c/c' equal-weighted over every candidate (fractional, quarterly
    restore, diagnostics only); d/d' executable accounts of N slots of L (30 x 1M won main; 30 x 10M and
    100 x 1M confirm only) in the fixed-slot ledger of decision 103, quarterly decisions, 1,000 paths, one
    time-invariant priority order per path shared by d and d' (seed 20261221 + p), d' also sells a held name
    that enters the excluded set; e the stored monthly H-D accounts as reference. Ordered verdict on d' - d
    (first match): not gradable (reproduction fails or unfilled U1 > 5%) -> more risk (vol ratio > 1.15 or MDD
    5 pp deeper) -> return improved (delta >= +1.0 pp, >= 950 wins, both halves > 0) -> risk only lowered
    (delta > -1.0 pp and MDD 5 pp shallower or vol ratio <= 0.85) -> return worse -> not distinguishable.
    Gate A7: the follow-up's monthly H-D picks through the new per-account slicing must give the stored base
    row (0.1072882159677119) to 1e-9, else nothing runs. Runner lab/hd_base.py, Colab colab/hd_base.ipynb,
    results on Drive lab_crsp/hd_base. The H-D lifetime diagnostic (5-B) waits for its own spec fix (G112).
    Correction during the run (2026-12-21): the first Colab run passed A7 but line a (SPY) and the SPY side of
    the risk-matched reference came out NaN (missing SPY closes or first open not handled in `spy_growth`;
    cause inferred). Neither is judged and the d' - d statistics do not read SPY. Fixed as `VERSION = 2`
    (missing closes carried, count logged); ledger, slots, thresholds and seeds unchanged; the first run's
    publish files are kept as `*_v1.*` and the rerun records the largest change in the judged statistics.
    Result (2026-12-21, 1,000 paths, memo docs/research/lab/2026-12-21_hd_base_results.md): A7 passed (4e-10).
    Main setting (30 x 1M won): category 3 'risk only lowered' - delta +1.13 pp (826 wins, halves +2.09 /
    +0.11), MDD 5.31 pp shallower (threshold 5.0), vol ratio 0.849 (threshold 0.85), d 9.91% / -58.9% vs d'
    11.01% / -53.5%. Confirm settings split (30 x 10M same category; 100 x 1M not distinguishable at 948 wins,
    4.99 pp, 0.856), so 'depends on size'; both risk thresholds were cleared narrowly. Same-ledger lines: SPY
    10.04% / -55.2%, cap-weight 10.17% / -54.3% (excluded 10.50% / -50.3%), equal-weight 9.18% / -59.8%
    (excluded 11.02% / -54.3%), stored monthly H-D full account 10.73% / -56.0%. Rerun changed the judged
    statistics by at most 1.1e-8. Not new evidence; no setting or threshold is to be chosen from this.
