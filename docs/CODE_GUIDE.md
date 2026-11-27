# Code guide

This guide explains what each part of the code does, why it was designed that way, and which numbers are sourced from the literature and which are our own choices. Every parameter lives in `config.yaml` and is tagged `[SOURCED]` or `[CHOICE]`.

## The question

Can machine learning select stock pairs that move together, and does trading on their predicted spread reversion beat the classic distance rule of Gatev, Goetzmann and Rouwenhorst (GGR, 2006) after transaction costs? Nineteen dual-class share pairs (two share classes of the same company, in Switzerland, Germany, Sweden and the US) serve as ground truth: their link does not depend on prices, so the selection method can be checked against them.

## How the pieces fit together

Run in this order from the project root:

```
python -m src.download_data        # 42 tickers: the 19 pairs and 4 indices (frozen raw files)
python -m src.audit_data           # data-quality report
python -m src.clean_data           # clean prices and returns for those 42 tickers
python -m src.screen_universe      # list of listed equities per country (Yahoo screener)
python -m src.download_universe    # size filter and prices of the whole universe
python -m src.build_universe       # country calendars and clean returns for the universe
python -m src.gatev                # step 3: GGR distance benchmark
python -m src.pca_kmeans           # step 4: PCA + k-means selection and recovery of the 19 pairs
python -m src.recovery_extended    # task D: secondary recovery result on the extended set of 56 pairs
python -m src.scan_reversals       # diagnostic list of one-day price reversals (nothing is changed)
python -m src.ml_dataset           # step 5: observations, labels, features
python -m src.ml_models            # step 5: models and walk-forward validation (development only)
python -m src.ml_predict_test      # step 6: final models predict the test period (used once)
python -m src.backtest             # step 6: all strategies, net of costs
python -m src.ml_walkforward_test  # step 7: models refitted every test year
python -m src.backtest             # again, to add the walk-forward strategies
python -m src.robustness_stats     # step 7: bootstrap, Holm, by year, profit by pair type
python -m src.robustness_design clusters   # step 7: cluster-count sensitivity
python -m src.robustness_design calendar 0.3   # step 7: country calendars with 30% (then 0.7) active share
python -m src.robustness_design calendar 0.7
python -m src.robustness_design gatev 0.3 CH   # GGR on those data, one run per share (0.3, 0.7) and country (CH, DE, SE, US)
python -m src.robustness_design calendar_summary   # compare 30%, 50% (main) and 70%
python -m src.verify_environment   # checks this environment reproduces the step 5 validation results
```

## Module by module

**`config.yaml`** is the single source of truth: dates, thresholds and every choice, with its source or justification. Nothing is hard-coded in the scripts.

**`src/utils.py`** loads the config and sets the random seed (42) for reproducibility.

**`data/dual_class_pairs.csv`** lists the 19 verified pairs with the economic ratio between the two classes and a source for each.

**Steps 0-1: `download_data.py`, `audit_data.py`, `clean_data.py`.** Raw prices are downloaded once and frozen with a manifest (sha256 hash of each file), so the starting data cannot silently change. The audit looks for gaps, flat runs and suspicious moves. Cleaning follows written rules and never edits the raw files: for example, Alphabet class C (GOOG) did not exist before 3 April 2014, so earlier Yahoo values are masked. Returns are computed from adjusted prices (they include dividends and splits) on each stock's own trading days, so no future information leaks in.

**Step 2: `screen_universe.py`, `download_universe.py`, `build_universe.py`.**
- The universe is every equity on each country's main exchange (SIX, Xetra, Nasdaq Stockholm, NYSE and Nasdaq), taken from the Yahoo screener, without manual downloads.
- Tickers in the bottom 10% by market cap in their country are dropped, following Do and Faff (2012). Tickers without a market cap are dropped too.
- Closed-end funds, ETFs and preferred shares are removed by name (list saved in `results/universe_excluded_by_name.csv`) because they form near-identical pairs that are not stock pairs. This removed 210 tickers.
- Each country has its own trading calendar: dates on which at least 50% of its listed stocks have a price. Gaps are never filled.
- Pairs are formed only inside a country (same currency, same trading hours).
- Known limits, stated openly: the list contains today's listings (survivorship bias) and foreign companies cross-listed on Xetra.

**Step 3: `gatev.py`, the GGR benchmark.** Sourced from GGR (2006): formation window of 12 months, trading window of 6 months, 20 pairs, entry at 2 standard deviations, exit when the spread crosses zero. Our approved choices: a new portfolio starts every month (as in GGR, so six overlap), the position opens the day after the signal (Do and Faff, 2010), and the 20 best pairs are chosen in each country separately.
- In each formation window a stock is eligible only if it has a price on every day, has no daily return above +100% or below -50% (data errors), and is not among the least liquid 10% by median dollar volume.
- Prices are normalised to 1 at the start of the window; the distance of a pair is the sum of squared differences of the two normalised series; the 20 smallest distances are traded.
- All results so far are gross of transaction costs.

**Step 4: `pca_kmeans.py`.** In each formation window, the daily returns of each eligible stock are standardised, PCA keeps the components that explain 70% of the variance (the stocks are then points in that space), and k-means groups the points. The number of clusters k is chosen by the silhouette score among 5, 10, 15, 20, 30, 50, 80, using formation data only. Candidate pairs must be in the same cluster and are ranked with the same GGR distance, so the only thing that changes with respect to the benchmark is which pairs are allowed. The 20 best are traded with the GGR rules.
- Recovery of the 19 pairs is measured per window: the pair is recovered if both stocks share a cluster and the pair is among the 20 selected. The same-cluster share is compared with the probability that two random stocks share a cluster (chance baseline).
- Other same-company A/B pairs found by the method are listed separately as probable dual-class pairs (never counted as errors, never used as truth) in `results/probable_dual_class_candidates.csv`.
- Each window is cached, so a long run can be stopped and restarted.

## Why these designs (anticipated questions)

- *Why dual-class pairs as ground truth?* The two share classes are claims on the same company, so their relationship is economic and independent of the prices the method uses to choose pairs.
- *How is look-ahead avoided?* Eligibility, PCA, clustering and the number of clusters use formation-window data only; returns use each stock's own trading days; the next-day entry rule avoids trading on the same price that generated the signal.
- *Why a return-error rule in formation only?* Applying it in the trading window would drop stocks because of what happens in the future. The `strict` variant in `results/gatev_*` shows the effect and is reported separately.
- *Why are results still gross?* Costs are step 6; they are reported as a grid anchored on Do and Faff (2012), never as a single number.
- *Survivorship bias?* The universe contains today's listings. This is a declared limitation; an optional extension on one country with historical constituents would measure its size.
- *Why did the first benchmark run show Sharpe 3.2 in the US?* Closed-end funds formed near-identical pairs. After the name filter the US benchmark drops to about 0.6. Inspecting suspiciously good results before reporting them is part of the method.

## Step 5: machine-learning filter (`ml_dataset.py`, `ml_models.py`)

**Idea.** The GGR rule opens a trade every time the spread of a selected pair goes beyond 2 formation standard deviations. The model does not choose pairs or entries: it only decides, at each signal, whether to take the trade. Same entries as the benchmark, so the comparison changes one thing only.

**Dataset (`ml_dataset.py`).** One observation is one signal day of one pair selected by PCA + k-means (844,265 observations, 2011-2026). For each horizon h (5, 10, 20 days) the label is 1 if the trade (opened at the next day's close, closed when the spread crosses zero or after at most h days) has a positive gross P&L. The dataset reproduces the GGR simulation exactly (checked on a random sample of pair-windows). Features use data up to the signal day only: spread size and recent changes, spread volatility, returns of the rich and the cheap leg (legs are oriented by the spread because the order of tickers within a pair is arbitrary), formation-window correlation, distance and number of zero crossings (Do and Faff, 2010), days since trading began, and country.

**Models and validation (`ml_models.py`).** Logistic regression, decision tree, XGBoost, neural network (scikit-learn MLP) and Gaussian process (fitted on a seeded random sample of 3,000 training rows for computational reasons), each with a small hyperparameter grid to limit multiple testing. Walk-forward validation inside the development period: validate on each year 2013-2019, train on earlier years whose trades ended at least 28 calendar days (20 trading days) before the validation year starts, so no training label overlaps the validation period. The hyperparameters with the lowest mean out-of-fold log loss are kept. The test period (2020 onwards) is never loaded in this step; it is used once, in step 6.

**Result of the development period.** Predictive power is weak: AUC 0.52-0.54 (0.50 is chance), log loss 0.689-0.695 against 0.693 for a coin flip. The best model, XGBoost at horizon 20, raises the mean gross P&L per trade from about 0.07% (all signals) to about 0.12% (trades the model takes). Simple models win (strongest regularisation, shallowest trees, smallest network), and the Gaussian process collapses to a constant prediction. Whether such a small gain survives transaction costs is tested in step 6; negative results are reported as they are.

## Step 6: backtest net of transaction costs (`ml_predict_test.py`, `backtest.py`)

**Test discipline.** The final models are fitted once on the whole development period (2011-2019, with a 28-day embargo before the test period) using the hyperparameters chosen in step 5, and predict the test period (2020-2026). The code and the development data were frozen before this (SHA-256 hashes in `results/test_freeze_manifest.json`); no code was changed after seeing test results. The primary ML strategy (XGBoost, 20 days, 50% threshold) was fixed beforehand as the model with the best development log loss; all other variants are secondary and reported in full. The test-period results of the two benchmarks (GGR and PCA + k-means without ML) had already been seen in steps 3-4 (gross, nothing tuned on them).

**Strategies.** GGR distance pairs; PCA + k-means pairs, every signal taken when flat; the same with a cap of h days on the holding period (needed to isolate the effect of the filter); and PCA + k-means pairs filtered by each model at horizon h and probability threshold 40%, 50%, 60% (45 variants). A signal is traded only if the pair has no open position, the spread has not already crossed zero the next day, and (for ML) the predicted probability exceeds the threshold. A trade belongs to the test period if it opens on or after 1 January 2020. With no cap and no model, the simulator reproduces the series of steps 3-4 (maximum daily difference 1e-16).

**Costs.** Charged when a trade opens, as a fraction of the capital in one leg. The anchor is 58 basis points per complete pairs trade: (9 bps commission + 20 bps market impact) x 2, the Do and Faff (2012) figures for recent years as described by Rad, Low and Faff (2016), section 4.4, checked verbatim on the authors' copy ("declines to 9 bps for recent years", "20 bps for 1989 onward", "we double these costs to cover each complete pairs trade"). The primary article was not accessible (paywall; SSRN blocks automatic download), so the source is declared as secondary. These are US institutional estimates applied to all four countries; the cost grid and the break-even cost let the reader apply a different level. Short-selling fees are not modelled (as in those studies). A grid from 0 to 100 bps is reported, together with the break-even cost (the cost at which the mean trade breaks even, equal to the mean gross P&L per trade).

**Statistics.** Annualised mean, volatility, Sharpe ratio and a Newey-West t-statistic (20 lags, because overlapping portfolios make daily returns correlated). Countries are pooled with equal weights.

**Result (test period, pooled over four countries).**
- At 58 bps the benchmarks are about break-even: GGR Sharpe 0.00 (break-even cost 56 bps), PCA + k-means 0.22, t = 0.64 (break-even 69 bps). Neither is significantly different from zero.
- The pre-specified ML strategy has a higher gross Sharpe (1.29) but is negative net of costs: -0.65 at 58 bps (t = -1.79). Capping the holding period creates many more trades, so every capped strategy, with or without the model, loses money at 58 bps.
- Filtering helps modestly at equal cap (break-even cost for h = 20: 32 bps ungated, 38 bps with XGBoost), not enough to cover the cost anchor.
- With a stricter 60% threshold the same model trades far less (3,814 trades, break-even 91 bps) and the net Sharpe is 0.56 (t = 1.92). This is a sensitivity result among 45 variants and cannot be selected after the fact; it is reported as such and tested further in step 7.
- Gross results are strong in Sweden, where many pairs are A/B shares of the same company, and weak in Germany.

## Step 7: robustness and extensions (`robustness_stats.py`, `ml_walkforward_test.py`, `robustness_design.py`)

- **`robustness_stats.py`** reads the saved backtests (no new simulation): stationary bootstrap (Politis and Romano, 1994; mean block 20 days, 5,000 draws) for confidence intervals of the net Sharpe ratio and of its difference from GGR; Holm correction (Holm, 1979) over all strategies with test trades, using Newey-West p-values; Sharpe by calendar year; profit by type of pair (verified dual-class, probable dual-class, other).
- **`ml_walkforward_test.py`** refits the models each test year using only past data (28-day embargo), with the hyperparameters of step 5, and `backtest.py` evaluates them as `mlwf_*` strategies. Conclusion unchanged.
- **`robustness_design.py`** checks two design choices without touching the main results: the calendar threshold (30%, 50%, 70% give identical clean data, and the full GGR backtest at 30% and 70% reproduces the main daily series to 1e-16: Sharpe 1.04 development, 0.99 test, gross, in `results/robustness_calendar.csv`) and the cluster count (extended grid up to 200 on a sample of windows; recovery changes little).
- **Exploratory strategy `pca_dualclass`:** PCA + k-means pairs restricted to verified or probable dual-class pairs. It was defined after the profit decomposition of the test period, so it is labelled exploratory; the development-period result (Sharpe 0.94 net, t 4.4) did not inform it and supports it. The Holm correction counts it in the family of 81 strategies.
- **Freeze note:** after the test predictions were made, `config.yaml` and `src/backtest.py` were extended with step 7 additions; all other frozen files are unchanged (hashes in `results/test_freeze_manifest.json`).

## Environment and reproducibility check (`verify_environment.py`)

- **What happened.** Steps 5-7 ran on a Linux machine (Python 3.10) whose package versions were not recorded. On the author's Mac xgboost was not installed at all, so the original environment could not be listed with `pip freeze`.
- **What was done.** A new environment `.venv` (Python 3.10, conda, plus `llvm-openmp`, which xgboost needs on macOS) with the packages imported by `src/`, pinned in `requirements.txt`.
- **How it is checked.** `python -m src.verify_environment` re-computes, on the development period only, the out-of-fold metrics of the selected hyperparameters of every model and horizon (15 configurations x 7 validation years) with the frozen functions of `ml_models.py`, and compares them with the saved `results/ml_cv_results.csv`. Result (`results/environment_check.csv`): largest log-loss difference 1.6e-10 (xgboost; 0 or 1e-16 for the other models), same number of trades taken in all 105 cases. The new environment reproduces the step 5 results; nothing was re-tuned and the test period was not loaded.
- *Why not just re-run everything?* The check targets the step most sensitive to library versions (model fitting); the other steps are deterministic pandas/numpy arithmetic.

## Scan for one-day price errors (`scan_reversals.py`, diagnostic only)

- **Why.** Yahoo shows SSAB-B.ST at 42.00 on 29 July 2025 (-27%, then +37% the next day) while Investing.com shows 57.16 and the A share moved -0.9%. Such errors are not caught by the return-error rule (+100% / -50%).
- **What it does.** Lists every day on which a stock's return is beyond +/- 20% (`cleaning.review_flag_abs_return`, already approved) and the next trading day moves the other way, with `reversal_share` = share of the first move undone by the second, in log returns (1 = exactly undone). Nothing is changed in the data. Output: `results/data_reversal_scan.csv` (local, git-ignored, used by `variant_setup.py`); the repository holds `results/data_reversal_scan_public.csv`, the same rows without the three Yahoo price columns (`close_before`, `close_day`, `close_next`).
- **First reading.** 10,974 candidate days; 697 with `reversal_share` between 0.8 and 1.2. They cluster on a few dates: 29 July 2025 (six Stockholm large caps, including SSAB-B, Trelleborg B and Tele2 B) and 8 September 2025 (22 Stockholm small caps, all +20-43% then back), which look like data-feed errors, and March 2020 (US), which looks like genuine crash volatility. ISN.SW on 9 April 2024 (-78%, then +398%) is another evident error. Maersk on Xetra (DP4A/DP4B, 29 March 2023) has an adjusted return of -165% (negative adjusted price); it is outside every open trade and excluded by the -50% rule in formation windows.

## Price corrections (`utils.apply_price_corrections`, config `cleaning.price_corrections`)

- **Rule.** A single Yahoo price is corrected only when two independent sources agree on a different value. The raw files are never edited: the correction is applied when the clean data are built, in both `clean_data.py` (42 tickers) and `build_universe.py` (universe). The close takes the confirmed value; the adjusted close takes the confirmed value times Yahoo's own adjustment factor of that day (adjusted close / close), so dividends stay adjusted as before. Volume is not changed.
- **Safety checks.** The code stops if a source file present in `data/external/` does not have the recorded sha256, or if Yahoo's value is no longer the one that was verified (for example after a new download).
- **SSAB-B.ST, 29 July 2025.** Yahoo 42.00; Nasdaq Nordic 57.16 (day range 57.12-58.30) and Investing.com 57.16; SSAB-A moved -0.9%. All other days from 15 July to 30 September 2025 agree to 2e-6. On 8 September 2025 SSAB-B agrees in all sources (52.82). Corrected to 57.16. Volume left unchanged because the sources disagree (2.17M against 1.79M).
- **TEL2-B.ST, 29 July 2025.** Yahoo 191.10; Nasdaq Nordic 151.45 (day range 149.75-151.60, downloaded from the public Nasdaq Nordic API, orderbook TX225) and Investing.com 151.45; TEL2-A unchanged; same day as the SSAB-B error. All other 43 days of July-August 2025 agree. Corrected to 151.45.
- **Days without trading (`utils.apply_no_trading_days`, config `cleaning.no_trading_days`).** ISN.SW (Intershop) on 5, 8, 9 April 2024: trading was suspended for a 1:5 share split (company release of 5 April 2024), Investing.com has no data and Yahoo shows zero volume with invented prices (128.40, 112.60, 24.84 = 124.20 / 5). The three days become missing (close, adjusted close, volume); nothing is filled in. SIX was not reachable automatically, so the issuer's release replaces it as second source.
- **Not corrected.** XCA.DE (Credit Agricole on Xetra) on 20 March 2020: +32% on 50 shares, then back; the Frankfurt venue shows +0.5%, but no Xetra source was reachable, so the rule (two sources on a different value) is not met. Left unchanged and declared. The nine US cases of March 2020 and LILA/TRTX were confirmed by Investing.com as real moves. Full list: `results/data_verification.csv`.
- **Planned sensitivity (approved).** The other candidate days of `results/data_reversal_scan.csv` with `reversal_share` between 0.8 and 1.2 (a [CHOICE], approved) are not corrected; in the single recomputation they are set to missing in a separate copy of the data, and GGR, PCA + k-means and the same-company strategy are re-run on it (gross and net) to show whether the results depend on them.
- **Status.** The rule is in place but the dependent results have NOT been recomputed yet: one single recomputation is planned after tasks D and E. Until then the tables in `results/` are those of the uncorrected data.

## Swiss second trading lines (`build_universe.py`, config `universe.name_exclude.second_line_regex`)

- **What they are.** SIX lets a company open a separate order book with its own security number for a share buyback, "commonly referred to as a second trading line" (SIX, *Separate trading lines*; Baer & Karrer, 2026). The buyer on that line is the company; the 35% Swiss withholding tax is deducted from the price paid to sellers (Mondaq, 2024), so the line trades below the main line. It is the same share, not a share class, and an investor cannot buy it or sell it short.
- **How it was found.** While classifying the 54 probable dual-class pairs in task D (after the test results had been computed), seven of them turned out to be a main line paired with its own second line (Yahoo shortName "... 2. LINIE"). They made 13.6% of the GGR gross profit in the test period with only 3% of the trades (245 bps per trade), and lost money in the development period. As with the closed-end funds in step 3, a result that looked too good was traced to securities that should not be in the universe.
- **Rule.** Tickers whose Yahoo shortName matches `2[.,] ?LINIE` are removed from the universe (11 Swiss tickers, list in `results/universe_excluded_second_lines.csv`). This is a correction of the universe definition, declared as made after the test freeze; results before and after the filter are both reported.

## Extended ground truth (task D, `data/dual_class_pairs_extended.csv`, `recovery_extended.py`)

- **Classification of the 54 probable pairs.** 32 pairs of two share classes of one company on one exchange (22 Swedish, 3 German, 7 US), 3 tracking-stock pairs (Liberty Braves / Atlanta Braves, Liberty Formula One, Liberty Live), 4 foreign listings (Alphabet, Ericsson, Maersk on Xetra; Petrobras ADRs), 1 pair of different entities (Brookfield Renewable partnership and corporation), Roche bearer share and participation certificate, 10 pairs involving second trading lines, 3 false positives (different cantonal banks; Latour and Oresund).
- **Added (37), each with an official source in `source_url`.** The 32 share-class pairs (Swedish listings and ISINs from the public Nasdaq Nordic API; German company investor pages; US SEC filings), the 3 tracking stocks, Maersk on Xetra (classes named A and B; Nasdaq Copenhagen ISINs) and Roche (Genussscheine exchanged 1:1 for participation certificates on 17 March 2026, same dividend rights, so Yahoo's ROP history is continuous).
- **Not added.** Alphabet and Ericsson on Xetra (the two Yahoo lines have the same name and no official Xetra source could be reached to tell the classes apart), Petrobras (preferred shares have different dividend rights), Brookfield (two entities), second lines, false positives.
- **Primary and secondary results.** The 19 original pairs remain the primary recovery result (`pca_kmeans.py`). `recovery_extended.py` repeats the same per-window computation for all 56 pairs, using the frozen functions without changing them (checked on a window: identical results for the original pairs). The 37 added pairs were found by the method itself, so their recovery is biased upwards; this is stated in the report.
- **Exploratory strategy unchanged.** `pca_dualclass` keeps its frozen definition (ticker and company-name rules of `pca_kmeans.py`); it is only recomputed on the corrected universe.

## Confirmation on new countries (task E, `confirmation_setup.py`, config `confirmation`)

- **Why.** The exploratory strategy `pca_dualclass` was defined after looking at the test-period profit decomposition, so it needs data that played no role in its definition.
- **Written before any new data were seen.** Countries Denmark and Finland (Nasdaq Copenhagen and Helsinki, Yahoo screener codes CPH and HEL); all other rules copied unchanged from the main config; strategy and same-company rule unchanged (same functions `stem` and `words` of `pca_kmeans.py`); success criteria in `confirmation.success`: pooled DK + FI, test period, net of 58 bps, Sharpe above 0 and Newey-West t at least the approved threshold, at least 100 test trades (otherwise "inconclusive"). The development period is reported alongside. The result is reported whatever it is.
- **How it runs.** `confirmation_setup.py` writes `runs/confirmation_dkfi/config.yaml` (a copy of the main config where only `data.countries` and `universe.screen` differ; the script prints the differences) and the verified A/B pairs of the two countries (Nasdaq Nordic API: Carlsberg, Rockwool, Maersk, Kesko, Stora Enso), which `pca_kmeans.py` needs for its per-country recovery report. The unchanged scripts then run with `PAIRS_ROOT=runs/confirmation_dkfi`, a one-line option in `utils.py` that changes the project root; by default it is the repository, so nothing else changes.

## Single recomputation after tasks B-E (approved decisions)

- **ML models.** Removing the second lines also changes a few Swiss development rows. The hyperparameters chosen in step 5 (`results/ml_selected_hyperparameters.json`) stay frozen and step 5 is not re-run; `ml_predict_test.py` refits the final models on the corrected development data, as it always does. The primary strategy stays XGBoost, 20 days, 50%. `verify_environment.py` remains the proof of the environment on the frozen dataset and is not re-run.
- **Isolating the second-line filter.** Besides the old results (before) and the new ones (after: data corrections and filter), an intermediate run with the data corrections but without the filter is made for GGR, PCA + k-means and `pca_dualclass`, so the effect of the filter alone is shown.
- **Reversal sensitivity.** Run with the same mechanism (separate folder, `PAIRS_ROOT`), the candidate days being treated as days without trading.

## Results of the single recomputation (11 November 2026)

- **Before and after** (test, net Sharpe at 58 bps): GGR 0.00 -> -0.31, PCA + k-means 0.22 -> 0.09, pre-specified ML -0.65 -> -1.14, exploratory same-company 0.86 -> 0.74. The intermediate run (data corrections without the second-line filter, `runs/no_second_line`) gives -0.12, 0.13 and 0.88, so both corrections matter. Before the corrections, trades on the three wrong prices made 15-20% of the gross profit (false spikes open and close trades); without those trades and the second lines, the old mean profit per trade equals the new one (ML 29.7 vs 30.2 bps), so the change is explained.
- **Holm.** No strategy is significantly positive after costs any more (exploratory: adjusted p 0.12).
- **Recovery.** Unchanged for the 19 pairs (97% same cluster, 67% selected, GGR 61%); `recovery_extended.py` reproduces these numbers exactly for the 19 and gives 84% / 52% for the 37 added pairs (secondary, biased).
- **Reversal sensitivity** (`runs/reversals`, 694 days of 398 tickers as days without trading): conclusions unchanged.
- **Confirmation on Denmark and Finland** (`runs/confirmation_dkfi`): net Sharpe 0.07, t 0.21, 929 test trades: **not confirmed** by the pre-registered criterion. Development period of the two countries 0.82 net (t 4.2).
- **Technical note found during the confirmation.** `backtest.py` checks that its series equal those of steps 3-4. In the main data the difference is 1e-16; in Denmark and Finland it is 2e-3, because in 11 small-universe windows the clusters offer fewer than 20 candidate pairs: `pca_kmeans.py` divides the portfolio by 20 (missing pairs as uninvested capital), `backtest.py` by the number of pairs actually selected. It cannot affect the main results (no such window there), and the confirmation criterion uses `backtest.py`, the same code as the main exploratory result. Documented, not changed.

## Change log after the test freeze
- Task A (housekeeping): universe count in the report corrected to 4,736 (4,946 downloaded minus 210 removed by name; sum of `results/universe_summary.csv`); run order completed in README and this guide; superseded config entries removed (`costs.bps_grid`, `models.hyperparameters`, `universe.index_per_country`) and `universe.screen` marked as approved; new `src/verify_environment.py`; GGR backtest at 30% and 70% calendars run. No result of the main analysis changed.
- Task B (data): SSAB-B.ST and TEL2-B.ST corrections and Intershop no-trading days added (above), Swiss ratio links added, source files with sha256 in `data/external/` (git-ignored), new `src/scan_reversals.py`, entry added to `post_freeze_changes` in `results/test_freeze_manifest.json` (original hashes untouched). Results to be recomputed once, after tasks D and E.

## Before submission (open items)
1. ~~Cost figures~~ declared as secondary (Rad, Low and Faff, 2016, checked verbatim) in config, report and this guide (task C). If the primary article is obtained (university library), check section 3 of Do and Faff (2012).
2. ~~SSAB-B on 29 July 2025~~ verified and corrected (see Price corrections); ~~Swiss share ratios~~ linked to company documents in `data/dual_class_pairs.csv` (Lindt share information page, Swatch Articles art. 4, Schindler Financial Report 2023). Tele2 B corrected, Intershop suspension days masked, Credit Agricole on Xetra not verifiable (declared); see `results/data_verification.csv`. Results to be recomputed once, after tasks D and E.
3. Optionally verify the 54 probable dual-class pairs (`results/probable_dual_class_candidates.csv`) and add them to the ground truth.
4. ~~Pin `requirements.txt`~~ done (task A), versions checked by `src/verify_environment.py`.
5. Optional extension: historical constituents for one country to measure survivorship bias.
6. Attribution headers and AST-identity check: add the attribution comment (`#`, not a docstring) to every `.py` file, check that each file's AST is identical to the committed version, record the change in `post_freeze_changes` of `results/test_freeze_manifest.json`.
7. AI tools declaration: write the declaration of the tools used (README and appendix of the paper).
