# Code guide

This guide explains what each part of the code does, why it was designed that way, and which numbers are sourced from the literature and which are our own choices. Every parameter lives in `config.yaml` and is tagged `[SOURCED]` or `[CHOICE]`. Steps 5-7 (labels, models, costs, robustness) will be added as they are built.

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
