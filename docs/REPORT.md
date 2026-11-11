# Dual-Class Shares as Ground Truth for Machine-Learning Pairs Trading

## 1. Question and design
We ask whether machine learning can select stock pairs that move together, and whether trading on predicted spread reversion beats the distance rule of Gatev, Goetzmann and Rouwenhorst (2006, GGR) after costs. Nineteen verified dual-class share pairs (two share classes of one company; Switzerland, Germany, Sweden, US) serve as ground truth for selection: their link does not depend on prices. Development period 2010-2019, test period 2020-2026 (used once, code frozen beforehand). Everything is reported in full, including negative results.

**Data.** Daily Yahoo Finance prices, 2010-2026. Universe: every equity on each country's main exchange (SIX, Xetra, Nasdaq Stockholm, NYSE and Nasdaq), pairs formed within a country. Filters: bottom 10% by market cap dropped (Do and Faff, 2012), closed-end funds, ETFs and preferred shares removed by name, and in each formation window only stocks with a price on every day, no daily return above +100% or below -50% (data errors), and not in the least liquid 10% by median dollar volume (the liquidity exclusion follows Fil, arXiv:2010.01157). 4,946 tickers downloaded, 4,736 after the name filter.

**Benchmark (GGR).** 12-month formation, 6-month trading, 20 pairs per country, entry at 2 formation standard deviations, exit when the spread crosses zero, a new portfolio every month, entry the day after the signal (Do and Faff, 2010).

**Selection with machine learning.** In each window: PCA (70% of variance) on standardised returns, k-means with k chosen by silhouette on formation data, pairs ranked by the GGR distance but only inside a cluster.

**ML filter.** At each GGR signal day, models (logistic regression, decision tree, XGBoost, neural network, Gaussian process) predict whether the trade, closed at convergence or after at most h = 5, 10, 20 days, ends with positive gross P&L. 844,265 observations, 17 features known at the signal day. Walk-forward validation on 2013-2019 with a 28-day embargo, hyperparameters from small grids by out-of-fold log loss.

**Costs.** 58 basis points per complete pairs trade, (9 commission + 20 market impact) x 2. The figures are those of Do and Faff (2012) for recent years, taken from the secondary description in Rad, Low and Faff (2016, section 4.4, checked verbatim); the primary article could not be accessed. They are US institutional estimates and are applied to all four countries, so a grid of 0-100 bps and the break-even cost are reported for every strategy. Short-selling fees are not modelled.

## 2. Results
**Recovery of the 19 dual-class pairs (2010-2026 windows).** Both stocks fall in the same cluster in 97% of windows (chance: 7%) and the pair is among the 20 selected in 66% of windows, against 61% for the GGR distance alone. With cluster count up to 200 the figures barely change (97% / 71% on a sample of windows), so the result does not depend on k. The silhouette score keeps rising with k, which signals weak cluster structure: the distance ranking, not the clusters, does most of the work. The method also finds 54 further same-company pairs that are not in our list of 19 (Volvo, SKF, Ericsson, Roche and others); the list of verified pairs is therefore incomplete.

**Predictive power of the ML filter (development, out of fold).** Weak: AUC 0.52-0.54, log loss 0.689-0.695 against 0.693 for a coin flip. Simple models win; the Gaussian process predicts a constant.

**Backtest, test period, pooled, Sharpe ratio (Newey-West t, 20 lags).**

| Strategy | Gross | Net 58 bps | Break-even | Trades |
|---|---|---|---|---|
| GGR distance | 0.99 | 0.00 (t 0.01) | 56 bps | 10,522 |
| PCA + k-means | 1.15 | 0.22 (t 0.64) | 69 bps | 9,780 |
| ML, pre-specified (XGBoost, 20 d, 50%) | 1.29 | -0.65 (t -1.79) | 38 bps | 22,237 |
| ML, same, refitted every year | 1.28 | -0.65 (t -1.80) | 38 bps | 22,221 |
| ML, sensitivity (XGBoost, 20 d, 60%) | 1.68 | 0.56 (t 1.92) | 91 bps | 3,814 |
| Same-company pairs only (exploratory) | 1.85 | 0.86 (t 3.39) | 105 bps | 4,210 |

Bootstrap 95% intervals (stationary, 20-day blocks) for the net Sharpe: GGR [-0.69, 0.61], PCA + k-means [-0.44, 0.82], pre-specified ML [-1.85, 0.06]; the difference between the pre-specified ML strategy and GGR is -0.65 [-1.46, -0.22]. Across 81 strategies the Holm correction leaves 34 significantly positive before costs and one after costs (the exploratory same-company strategy, adjusted p = 0.03); 36 are significantly negative after costs.

**Why does the ML filter not pay?** It raises gross returns modestly but the cap on the holding period creates many more trades, and each pays the cost. At equal cap the filter improves the break-even cost (20 days: 32 bps without filter, 38 bps with XGBoost), not enough to reach 58 bps.

**Where the profits come from.** Same-company pairs (the 19 verified plus the 54 found by the method, identified by ticker and company-name rules) are about 30% of GGR and PCA + k-means trades but 55-64% of their gross profit (mean gross profit per trade 123 bps, against 25-43 bps for other pairs). Trading only these pairs gives a Sharpe ratio of 2.13 gross and 0.94 net in the development period (t 4.4) and 1.85 and 0.86 in the test period; the net result is positive in every test year except 2021. This strategy was defined after looking at the profit decomposition of the test period, so it is exploratory; the development-period result, which did not inform the idea, supports it, but it should be confirmed on independent data.

## 3. Robustness
- Calendar rule: with 30%, 50% and 70% minimum active share, the clean data are identical (same dates, same returns), and the GGR backtest rerun on the 30% and 70% data gives the same daily returns (gross Sharpe 1.04 development, 0.99 test), so results do not depend on it.
- Software environment: the models were fitted on a machine whose package versions were not recorded; a new pinned environment reproduces all development-period validation metrics (largest log-loss difference 1.6e-10, `results/environment_check.csv`).
- Test discipline: the test period was not used for any choice; `results/test_freeze_manifest.json` stores hashes of the code frozen before the first test prediction. After the freeze, `config.yaml` and `src/backtest.py` were extended with step 7 additions only (walk-forward, exploratory strategy, new settings); the primary strategy's results are unchanged. Test results of the two non-ML benchmarks had been seen in steps 3-4 (gross, nothing tuned).
- Walk-forward refitting of the ML models during the test period does not change the conclusion.

## 4. Limitations
1. Survivorship bias: the universe is today's listings, so delisted stocks are missing. This probably flatters all strategies; its size is unknown (an extension with historical constituents on one country would measure it).
2. Costs come from a secondary description of Do and Faff (2012) (Rad, Low and Faff, 2016, checked verbatim); the primary article was not accessed. They are US estimates applied to Switzerland, Germany and Sweden, where costs may differ, which is why break-even costs are reported. Short-selling fees and borrow availability (relevant for small Swedish shares) are not modelled.
3. The list of 19 verified pairs is incomplete, the extra 54 pairs are identified by rules and not yet manually verified (some are second trading lines of the same share, such as ABB, or foreign listings of a share already in the list, such as Alphabet on Xetra).
4. Yahoo data: SSAB-B on 29 July 2025 is not verified; share ratios for Swiss companies lack links to company documents.
5. Foreign companies cross-listed on Xetra are included in the German universe.
6. The ML filter has little predictive power, so conclusions about it are about a weak signal; other targets or richer features were not explored.
7. Benchmark and exploratory results of 2020-2026 are one realisation of a market; the exploratory strategy is a hypothesis for confirmation, not a proven result.

## References
- Gatev, E., Goetzmann, W. N., Rouwenhorst, K. G. (2006). Pairs trading: Performance of a relative-value arbitrage rule. Review of Financial Studies 19(3), 797-827.
- Do, B., Faff, R. (2010). Does simple pairs trading still work? Financial Analysts Journal 66(4), 83-95.
- Do, B., Faff, R. (2012). Are pairs trading profits robust to trading costs? Journal of Financial Research 35(2), 261-287.
- Rad, H., Low, R. K. Y., Faff, R. (2016). The profitability of pairs trading strategies: distance, cointegration and copula methods. Quantitative Finance 16(10), 1541-1558.
- Krauss, C., Do, X. A., Huck, N. (2017). Deep neural networks, gradient-boosted trees, random forests: Statistical arbitrage on the S&P 500. European Journal of Operational Research 259(2), 689-702.
- Politis, D. N., Romano, J. P. (1994). The stationary bootstrap. Journal of the American Statistical Association 89(428), 1303-1313.
- Holm, S. (1979). A simple sequentially rejective multiple test procedure. Scandinavian Journal of Statistics 6(2), 65-70.
- Newey, W. K., West, K. D. (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. Econometrica 55(3), 703-708.
- Fil, M. arXiv:2010.01157 (liquidity exclusion in pairs trading).
