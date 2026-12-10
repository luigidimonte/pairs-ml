# Dual-Class Shares as Ground Truth for Machine-Learning Pairs Trading

## 1. Question and design
We ask whether machine learning can select stock pairs that move together, and whether trading on predicted spread reversion beats the distance rule of Gatev, Goetzmann and Rouwenhorst (2006, GGR) after costs. Nineteen verified dual-class share pairs (two share classes of one company; Switzerland, Germany, Sweden, US) serve as ground truth for selection: their link does not depend on prices. Development period 2010-2019, test period 2020-2026 (used once, code frozen beforehand). Everything is reported in full, including negative results and the corrections made after the freeze (section 3).

**Data.** Daily Yahoo Finance prices, 2010-2026. Universe: every equity on each country's main exchange (SIX, Xetra, Nasdaq Stockholm, NYSE and Nasdaq), pairs formed within a country. Filters: bottom 10% by market cap dropped (Do and Faff, 2012), closed-end funds, ETFs and preferred shares removed by name, Swiss second trading lines removed (section 3), and in each formation window only stocks with a price on every day, no daily return above +100% or below -50% (data errors), and not in the least liquid 10% by median dollar volume (the liquidity exclusion follows Fil, arXiv:2010.01157). 4,946 tickers downloaded, 4,736 after the name filter, 4,725 after removing 11 second trading lines. Three wrong Yahoo prices confirmed by two independent sources were corrected (section 3).

**Benchmark (GGR).** 12-month formation, 6-month trading, 20 pairs per country, entry at 2 formation standard deviations, exit when the spread crosses zero, a new portfolio every month, entry the day after the signal (Do and Faff, 2010).

**Selection with machine learning.** In each window: PCA (70% of variance) on standardised returns, k-means with k chosen by silhouette on formation data, pairs ranked by the GGR distance but only inside a cluster.

**ML filter.** At each GGR signal day, models (logistic regression, decision tree, XGBoost, neural network, Gaussian process) predict whether the trade, closed at convergence or after at most h = 5, 10, 20 days, ends with positive gross P&L. 844,524 observations, 17 features known at the signal day. Walk-forward validation on 2013-2019 with a 28-day embargo, hyperparameters from small grids by out-of-fold log loss (chosen once, before the freeze, and kept).

**Costs.** 58 basis points per complete pairs trade, (9 commission + 20 market impact) x 2. The figures are those of Do and Faff (2012) for recent years, taken from the secondary description in Rad, Low and Faff (2016, section 4.4, checked verbatim); the primary article could not be accessed. They are US institutional estimates and are applied to all countries, so a grid of 0-100 bps and the break-even cost are reported for every strategy. Short-selling fees are not modelled.

## 2. Results
**Recovery of the 19 dual-class pairs (primary result, 2010-2026 windows, share of pair-windows).** Both stocks fall in the same cluster in 97% of windows (chance: 7%) and the pair is among the 20 selected in 67% of windows, against 61% for the GGR distance alone. With cluster count up to 200 the figures barely change (97% / 71% on a sample of windows), so the result does not depend on k. The silhouette score keeps rising with k, which signals weak cluster structure: the distance ranking, not the clusters, does most of the work.

**Extended ground truth (secondary result).** The method also selected 54 further same-company pairs. Checked one by one on official sources (Nasdaq Nordic, SEC filings, company documents), 37 are genuine pairs of share classes or tracking stocks of one company and were added; the others are second trading lines of the same share, foreign listings whose classes could not be identified, different legal entities or false positives. On the 37 added pairs: same cluster 84% (chance 6%), selected 52% (GGR 51%); on all 56: 89% and 58% (GGR 55%). **Caveat:** the 37 pairs were found by the method itself, so their recovery is biased upwards; the 19 original pairs remain the primary result.

**Predictive power of the ML filter (development, out of fold).** Weak: AUC 0.52-0.54, log loss 0.689-0.695 against 0.693 for a coin flip. Simple models win; the Gaussian process predicts a constant.

**Backtest, test period, pooled, Sharpe ratio (Newey-West t, 20 lags).**

| Strategy | Gross | Net 58 bps | Break-even | Trades |
|---|---|---|---|---|
| GGR distance | 0.73 | -0.31 (t -0.96) | 39 bps | 10,462 |
| PCA + k-means | 1.11 | 0.09 (t 0.25) | 59 bps | 9,743 |
| ML, pre-specified (XGBoost, 20 d, 50%) | 1.29 | -1.14 (t -3.29) | 30 bps | 21,997 |
| ML, same, refitted every year | 1.22 | -1.19 (t -3.40) | 28 bps | 21,812 |
| ML, sensitivity (XGBoost, 20 d, 60%) | 1.53 | 0.55 (t 1.73) | 89 bps | 3,613 |
| Same-company pairs only (exploratory) | 1.75 | 0.74 (t 2.87) | 100 bps | 3,997 |

Bootstrap 95% intervals (stationary, 20-day blocks) for the net Sharpe: GGR [-0.99, 0.30], PCA + k-means [-0.54, 0.70], pre-specified ML [-2.13, -0.42]; the difference between the pre-specified ML strategy and GGR is -0.83 [-1.49, -0.36]. Across 81 strategies the Holm correction leaves 32 significantly positive before costs and none after costs; 52 are significantly negative after costs (among them the pre-specified ML strategy, adjusted p = 0.03). The exploratory same-company strategy has an unadjusted p of 0.004 but an adjusted p of 0.12.

**Why does the ML filter not pay?** It raises gross returns modestly but the cap on the holding period creates many more trades, and each pays the cost. At equal cap the filter improves the break-even cost (20 days: 24 bps without filter, 30 bps with XGBoost), far from 58 bps.

**Where the profits come from.** Same-company pairs (the 19 verified plus the probable ones identified by ticker and company-name rules) are 37-41% of GGR and PCA + k-means trades but 70-87% of their gross profit (mean gross profit per trade 91-100 bps, against 9-31 bps for other pairs). Trading only these pairs gives a Sharpe ratio of 2.16 gross and 0.97 net in the development period (t 4.6) and 1.75 and 0.74 in the test period; the net result is positive in every test year except 2021. This strategy was defined after looking at the profit decomposition of the test period, so it is exploratory.

**Independent confirmation on Denmark and Finland (pre-registered, negative).** Before any data of the two countries were downloaded, the success criteria were fixed and committed (`config.yaml`, section `confirmation`; commit of 11 November 2026, 14:28): same pipeline and same-company rule unchanged; pooled Denmark and Finland, test period, net of 58 bps, Sharpe above 0 and Newey-West t at least 1.96, with at least 100 trades. Result: net Sharpe 0.07, t 0.21, 929 trades (gross 0.29, break-even 76 bps). **The strategy is not confirmed.** In the development period of the two countries, which is also new data, it earns 0.82 net (t 4.2), but this was not the pre-registered criterion. GGR and PCA + k-means are negative net of costs in both countries. The two universes are small (125 Danish stocks with a market cap on Yahoo, 172 Finnish), so the test has limited power.

## 3. Robustness and corrections after the freeze
- **Wrong Yahoo prices.** A scan of all stocks for one-day moves beyond 20% that reverse the next day (`results/data_reversal_scan_public.csv`, without Yahoo price levels) found a few clusters of suspect days. Each case touching a strategy's trades was checked on independent sources (`results/data_verification.csv`). Corrected only where two sources agree: SSAB B and Tele2 B on 29 July 2025 (Nasdaq Nordic and Investing.com), and Intershop on 5, 8, 9 April 2024 (trading suspended for a share split; Yahoo shows invented prices), set to missing. Nine US moves of March 2020 were confirmed as real and kept.
- **Swiss second trading lines.** While classifying the extra same-company pairs (after the test results were known), seven turned out to be a share paired with its own buyback line on SIX ("2. Linie"), on which only the company buys and the 35% withholding tax is deducted. These securities are not investable, so they were removed from the universe, as the closed-end funds had been in step 3. Before the removal they made 13.6% of the GGR gross profit in the test period with 3% of the trades.
- **Effect of the corrections (test period, net Sharpe at 58 bps).**

| Strategy | Before | Data corrections only | Corrections and second-line filter (final) |
|---|---|---|---|
| GGR distance | 0.00 | -0.12 | -0.31 |
| PCA + k-means | 0.22 | 0.13 | 0.09 |
| Same-company pairs (exploratory) | 0.86 | 0.88 | 0.74 |
| ML, pre-specified | -0.65 | (not run) | -1.14 |

  Before the corrections, trades on the three wrong prices made 15-20% of the gross profit of the strategies: the false spikes opened and closed profitable trades. All conclusions keep their sign; the benchmarks and the ML strategy become worse.
- **Sensitivity to the remaining suspect days.** Treating the 694 other candidate days (reversal of 80-120%) as days without trading: GGR -0.36, PCA + k-means 0.00, same-company 0.73 (test, net), so the results do not depend on them.
- Calendar rule: with 30%, 50% and 70% minimum active share the clean data and the GGR returns are identical.
- Software environment: the models were fitted on a machine whose package versions were not recorded; a new pinned environment reproduces all development-period validation metrics (largest log-loss difference 1.6e-10, `results/environment_check.csv`).
- Test discipline: the test period was not used for any choice of method or parameter. `results/test_freeze_manifest.json` keeps the hashes frozen before the first test prediction and lists every later change with its reason (step 7 additions, data corrections, second-line filter, extended truth, confirmation). The ML hyperparameters were not re-tuned after the corrections.
- Walk-forward refitting of the ML models during the test period does not change the conclusion.

### Non-positive adjusted prices

An additional data-quality check identified 3,114 non-positive adjusted price observations across three securities. These observations were masked, and returns spanning the affected intervals were excluded. The models and trading strategies were recomputed using the original selected hyperparameters.

The resulting headline Sharpe ratios and break-even transaction costs remained substantially unchanged, indicating that the main economic conclusions are robust to this additional cleaning procedure. This check was conducted after the original analysis.

## 4. Limitations
1. Survivorship bias: the universe is today's listings, so delisted stocks are missing. This probably flatters all strategies; its size is unknown.
2. Costs come from a secondary description of Do and Faff (2012) (Rad, Low and Faff, 2016, checked verbatim); the primary article was not accessed. They are US estimates applied to the European countries, where costs may differ, which is why break-even costs are reported. Short-selling fees and borrow availability (relevant for small Swedish shares) are not modelled.
3. Two data corrections and the second-line filter were made after the test results were known. They fix data and universe errors and are reported with their effect; they were not chosen to improve results (together they lower every headline result; the data corrections alone change the exploratory strategy by +0.02).
4. Yahoo data: Credit Agricole on Xetra (20 March 2020, a print of 50 shares) could not be checked on a Xetra source and is left unchanged; Alphabet and Ericsson on Xetra could not be assigned to their share classes. Many Danish stocks have no market cap on Yahoo and are excluded by the size rule.
5. Foreign companies cross-listed on Xetra are included in the German universe.
6. The ML filter has little predictive power, so conclusions about it are about a weak signal; other targets or richer features were not explored.
7. The exploratory same-company strategy is significant in the original countries before the multiple-testing adjustment but not after it, and it was not confirmed on Denmark and Finland. It should be read as a hypothesis, not as a result.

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
- SIX Swiss Exchange, Separate trading lines, https://www.six-group.com/en/market-data/shares/separate-trading-lines.html
