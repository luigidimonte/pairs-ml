Dual Class Shares as Ground Truth for Machine-Learning Pairs Trading
Advanced Data Analytics, UNIL, autumn 2026. Author: Luigi Paolo Dimonte.
- Paper: paper.pdf (to be added)
- Video recording: (link to be added)
What it does
Can machine learning select stock pairs that move together, as shown by recovering dual-class share pairs,
and does trading on its predictions of spread reversion beat the classic pairs-trading rule of
Gatev, Goetzmann and Rouwenhorst (2006) after transaction costs?

Nineteen verified dual-class share pairs (Switzerland, Germany, Sweden, US) serve as ground truth for pair selection.
The code downloads daily Yahoo Finance prices (2010-2026), builds a universe of about 4,700 listed equities, runs the
GGR distance benchmark, a PCA + k-means selection, a machine-learning filter (logistic regression, decision tree,
XGBoost, neural network, Gaussian process), a backtest net of transaction costs and robustness checks.
Development period 2010-2019, test period 2020-2026 (used once).

Where to look:
- docs/REPORT.md: the write-up (method, results, limitations, references).
- docs/CODE_GUIDE.md: what each file does and why, with anticipated questions.
- config.yaml: every parameter, each tagged [SOURCED] or [CHOICE].
- results/: all saved outputs behind the report (tables as CSV/JSON).
Structure
Stage	Notebook (thin, calls src/)	Modules in src/
1. Get data	notebooks/01_get_data.ipynb	download_data, screen_universe, download_universe
2. Prepare	notebooks/02_clean.ipynb	audit_data, clean_data, build_universe, scan_reversals
3. Analyse	notebooks/03_model.ipynb	gatev, pca_kmeans, recovery_extended, ml_dataset, ml_models, ml_predict_test, backtest, ml_walkforward_test, export_daily_series, robustness_stats, robustness_design, verify_environment
4. Figures and tables	notebooks/04_figures.ipynb	figures (reads only results/ and runs/; writes results/figures/ and results/tables/)


Shared code: src/utils.py (paths, config, seed, price corrections), src/stages.py (helpers of the notebooks).
Variant runs of the unchanged pipeline in their own folders: src/variant_setup.py, src/confirmation_setup.py
(saved results of the Denmark and Finland confirmation in runs/confirmation_dkfi/results/).
data/dual_class_pairs.csv and data/dual_class_pairs_extended.csv: the verified pairs, with sources.

Each notebook runs top to bottom from a fresh kernel. By default it does not download or recompute anything: it checks
the local files against the sha256 manifests and displays the saved outputs in results/. Set DOWNLOAD = True
(notebook 01) or RUN = True (notebooks 02 and 03) to run the stage again.
What to install
Python 3.10. From the project root:
conda create -p ./.venv python=3.10 llvm-openmp   # llvm-openmp: needed by xgboost on macOS
conda activate ./.venv
pip install -r requirements.txt
Quick start
From the repository root, after installing the dependencies above:
python main.py
This regenerates the six figures and six tables from archived results and prints the headline Sharpe ratios. No market data or internet access is needed. It does not retrain the models or independently validate the archived estimates.
python main.py --check
python main.py --help
The first command checks the original acquisition manifests against local files. Missing licensed inputs are expected in a public clone.
Recompute the analysis (optional)
Use a separate working copy: computational stages can overwrite local outputs. Preserve the submitted archive. The original November 2026 data are required for historical reproduction; a new download is a replication on a different snapshot, not exact reproduction.
Command (append --allow-recompute to each)	Purpose
python main.py --stage get_data	Download new Yahoo data; use a fresh copy without old download caches
python main.py --stage clean	Audit and prepare existing local data
python main.py --stage model	Fit and evaluate with frozen hyperparameters
python main.py --stage robustness	Statistical and design robustness
python main.py --stage variants	Reversal and second-line sensitivity runs
python main.py --stage confirmation	Separate Denmark/Finland confirmation; downloads data
python main.py --full	Clean, model, robustness and variants in sequence using existing data


The --full mode does not redownload data, repeat hyperparameter selection, regenerate the historical before/after comparison, or rerun the independent confirmation. Do not use archived historical comparison tables as evidence for a new data run. Original model selection and environment-verification commands are retained in [Historical commands](docs/HISTORICAL_COMMANDS.md). The individual python -m src.<module> commands remain available. The four numbered notebooks are optional inspection interfaces; their default settings show archived outputs.

Runner and documentation changes: ChatGPT assistance; the statistical code and configuration are unchanged.
How long it takes and what it was run on
- Notebooks with default settings: seconds; they only read results/ and the manifests.
- Steps 5-7 (models, test predictions, walk-forward, robustness) were first run on a Linux cloud machine with
  4 cores, about 3.9 GB of RAM and Python 3.10, with long commands split into blocks and cached; the running time
  was not recorded and the package versions were not recorded either. python -m src.verify_environment shows that
  the pinned versions of requirements.txt reproduce the step 5 validation results (results/environment_check.csv).
- The single recomputation of 11 November 2026 (after the data corrections and the second-line filter) ran on a Mac
  with Apple M4, 16 GB of RAM, macOS, Python 3.10.22 (.venv), from 14:29 to 15:58 (about 1 h 29 min). No log file
  covers this run; the modification times of the output files show what it included: the clean data rebuilt from the
  downloads of 3 November 2026 (not downloaded again), steps 3-7 (gatev, pca_kmeans, recovery_extended,
  scan_reversals, ml_dataset, ml_predict_test, ml_walkforward_test, backtest, robustness_stats,
  robustness_design) and the variant runs runs/reversals, runs/confirmation_dkfi (including its Danish and
  Finnish download) and runs/no_second_line. It did not include the step 5 hyperparameter search
  (results/ml_cv_results.csv and results/ml_selected_hyperparameters.json last written on 6 November 2026)
  or verify_environment (run at 10:57, before the recomputation).
- Disk: about 3.6 GB for data, caches and variant runs on the author's machine. The full pipeline needs internet
  access to Yahoo Finance.
- Not run in the Nuvolos workspace: the results in results/ are the saved outputs of the runs above.
Where the data came from (data and licence)
- Yahoo Finance, daily prices and screener lists, obtained with the unofficial yfinance library (Apache 2.0,
  not affiliated with Yahoo). The yfinance documentation states that the Yahoo Finance API is intended for
  personal use only and refers to Yahoo's terms of use for the rights to the data. The data are therefore not
  redistributed: no Yahoo values (prices, market caps, volumes) are in this repository. The scripts of stage 1
  obtain them.
- What a fresh clone contains instead: the sha256 manifests of the files used for the reported results
  (data/raw/manifest_20261103.json, data/universe/screen_manifest_20261103.json,
  data/universe/universe_manifest_20261103.json, data/clean/*manifest.json) and public versions of three files
  without Yahoo values: data/universe/screen_20261103_public.csv and
  data/universe/universe_size_filtered_public.csv (tickers, names, exchange, country) and
  results/data_reversal_scan_public.csv (tickers, dates, returns, flags). The originals are git-ignored:
  src/screen_universe.py rewrites screen_<date>.csv, src/download_universe.py rewrites
  universe_size_filtered.csv and src/scan_reversals.py rewrites results/data_reversal_scan.csv, locally.
- Snapshot. Prices were downloaded on 3 November 2026 (end date 30 October 2026), with yfinance 1.3.0
  (recorded in the manifests; requirements.txt pins 1.8.0, the version of the verified environment).
  Yahoo data change over time, so the November screener and prices cannot be recomputed exactly: a new download will
  in general not match the hashes, and src/clean_data.py and src/build_universe.py stop on purpose if a corrected
  price is no longer the one that was verified. The manifests document what was used.
- Price corrections (config.yaml, cleaning): checked on Nasdaq Nordic, Investing.com and an issuer release.
  These source files are not redistributed (data/external/, git-ignored); each is identified by its sha256 in
  config.yaml. The corrections lowered the headline results (results/before_after_comparison.csv).
- Dual-class pairs (data/dual_class_pairs*.csv): compiled by the author from company, SEC, Nasdaq and exchange
  documents, each with its source.
Main results (test period 2020-2026, four countries, equal weights, after the data corrections and the second-line filter)
Strategy	Sharpe gross	Sharpe net at 58 bps	Break-even cost
GGR distance	0.73	-0.31	39 bps
PCA + k-means pairs	1.11	0.09	59 bps
PCA + k-means + ML filter (pre-specified: XGBoost, 20 days, 50%)	1.29	-1.14	30 bps
Same-company pairs only (exploratory, not pre-specified)	1.75	0.74	100 bps

- ### Sensitivity to non-positive adjusted prices

An additional robustness check masks non-positive adjusted prices and excludes returns spanning invalid-price intervals.

Using a separate working copy with the original data and frozen hyperparameters, run:

```bash
python -m src.build_universe_sensitivity
python main.py --stage model --allow-recompute
```

Existing computational caches and intermediate predictions must be removed from the working copy before recomputation.

The archived sensitivity results are available in `results/sensitivity_nonpositive_prices.csv`. The main economic conclusions remain unchanged.



The exploratory strategy was not confirmed on Denmark and Finland (pre-registered test: net Sharpe 0.07, t 0.21).
Negative and exploratory results are reported as such; see docs/REPORT.md.
Licence
Code: MIT (LICENSE). The licence does not cover third-party data (see above).