# Dual-Class Shares as Ground Truth for Machine-Learning Pairs Trading

**Advanced Data Analytics — HEC Lausanne, University of Lausanne**  
**Author:** Luigi Paolo Dimonte  
**Semester:** Autumn 2026

- **Research paper:** [paper.pdf](paper.pdf)
- **Video presentation:** [Watch the presentation](https://drive.google.com/file/d/1hlfgxk_MaK0PQObVsD7n8qSWsg-I3XKl/view?usp=sharing)

## Research question

Can machine learning improve the selection of economically
related securities and enhance pairs-trading profitability
after transaction costs relative to the classical distance
approach of Gatev, Goetzmann and Rouwenhorst (2006)?

## Project overview

This project uses nineteen independently verified dual-class
share pairs as an external benchmark for evaluating pair
selection across Switzerland, Germany, Sweden and the
United States.

The analysis covers approximately 4,700 equities and
combines three methodological approaches:

1. **Classical benchmark:** GGR distance-based pair selection.
2. **Unsupervised learning:** Principal Component Analysis
   (PCA) and k-means clustering.
3. **Supervised learning:** Logistic regression, decision
   trees, XGBoost, neural networks and Gaussian processes.

The supervised models predict the probability of positive
gross trade profitability across three holding-period caps
of 5, 10 and 20 trading days.

- **Development period:** 2010–2019
- **Test period:** January 2020–September 2026

The primary model specification was selected during
development. Subsequent data corrections, sensitivity
analyses and exploratory strategies are documented separately.

## Repository structure

| Directory or file | Description |
|---|---|
| `data/` | Data manifests and dual-class benchmarks |
| `notebooks/` | Stage-specific Jupyter notebooks |
| `src/` | Reusable Python modules |
| `results/` | Archived results, figures and tables |
| `runs/` | Alternative specifications and external confirmation |
| `docs/` | Technical and methodological documentation |
| `config.yaml` | Model parameters and configuration |
| `main.py` | Main execution interface |
| `requirements.txt` | Python dependencies |
| `LICENSE` | Source code licence |
| `paper_source/` | Script and formatted LaTeX tables for the research paper |
## Computational pipeline

| Stage | Notebook | Purpose |
|---|---|---|
| 1 | [01_get_data.ipynb](notebooks/01_get_data.ipynb) | Data acquisition |
| 2 | [02_clean.ipynb](notebooks/02_clean.ipynb) | Data preparation and cleaning |
| 3 | [03_model.ipynb](notebooks/03_model.ipynb) | Modeling, backtesting and robustness |
| 4 | [04_figures.ipynb](notebooks/04_figures.ipynb) | Figures and tables |

Each notebook is designed to run from top to bottom
in a fresh kernel.

By default, the notebooks inspect archived results and
verify available data manifests without downloading or
recomputing the analysis.

To execute individual computational stages, set:

- `DOWNLOAD = True` in notebook 01.
- `RUN = True` in notebooks 02 and 03.

Shared functionality is implemented in reusable Python
modules within `src/`.

## Additional documentation

- [Technical code guide](docs/CODE_GUIDE.md)
- [Detailed research documentation](docs/REPORT.md)
- [Model configuration](config.yaml)
- [Original dual-class benchmark](data/dual_class_pairs.csv)
- [Extended dual-class benchmark](data/dual_class_pairs_extended.csv)
## What to install

Python 3.10 is required. Run the following commands
from the repository root.

### macOS

```bash
conda create -p ./.venv python=3.10 llvm-openmp
conda activate ./.venv
pip install -r requirements.txt
```

### Linux / Nuvolos

```bash
conda create -p ./.venv python=3.10
conda activate ./.venv
pip install -r requirements.txt
```

The `llvm-openmp` package is included on macOS
to support XGBoost.
## Quick start

From the repository root, after installing the dependencies:

```bash
python main.py
```

This command regenerates the six figures and six tables from
archived results and prints the headline Sharpe ratios.

No market data or internet connection is required.
The command does not retrain the models or independently
validate the archived estimates.

### Additional commands

```bash
python main.py --check
python main.py --help
```

- `--check` verifies the original acquisition manifests against
  local files. Missing licensed inputs are expected in a public clone.
- `--help` displays the available execution options.

### Reproducing the paper's tables

The compact LaTeX tables used in the research paper
can be regenerated from the archived CSV results by running:

```bash
python paper_source/report_tables.py --inputs results/tables
```

The formatted tables are saved in `paper_source/tables/`.

| Paper table | Generated file |
|---|---|
| Table 1 – Pair recovery | `table2.tex` |
| Table 2 – Predictive performance | `table3.tex` |
| Table 3 – Trading performance | `table1.tex` |
| Table 4 – Bootstrap confidence intervals | `table4.tex` |

The script applies formatting, rounding and column
reorganization while preserving the underlying estimates.

The remaining two generated tables provide supplementary
results on data corrections and external confirmation.

## Recompute the analysis (optional)

Use a separate working copy because computational stages
can overwrite local outputs.

The original November 2026 data are required for exact historical
reproduction. A new download constitutes a replication using a
different data snapshot.

### Individual execution stages

| Command | Purpose |
|---|---|
| `python main.py --stage get_data --allow-recompute` | Download new Yahoo Finance data |
| `python main.py --stage clean --allow-recompute` | Audit and prepare local data |
| `python main.py --stage model --allow-recompute` | Fit and evaluate models with frozen hyperparameters |
| `python main.py --stage robustness --allow-recompute` | Perform statistical and design robustness checks |
| `python main.py --stage variants --allow-recompute` | Run reversal and second-line sensitivity analyses |
| `python main.py --stage confirmation --allow-recompute` | Run the Denmark and Finland confirmation |

### Full recomputation

```bash
python main.py --full --allow-recompute
```

This command executes cleaning, modeling, robustness checks
and variant runs sequentially using existing local data.

It does not:
- Download market data again.
- Repeat hyperparameter selection.
- Regenerate the historical before/after comparison.
- Repeat the independent external confirmation.

Use a fresh working copy without previous download caches
when obtaining new market data.

Archived historical comparison tables should not be interpreted
as evidence for a new data run.

Individual modules can also be executed using
`python -m src.<module>`.

The four numbered notebooks provide optional inspection
interfaces and display archived outputs by default.

Runner and documentation changes were made with ChatGPT
assistance. The statistical code and configuration remain unchanged.
How long it takes and what it was run on
## Computational resources and execution time

### Archived results

### Archived results

Running `python main.py` regenerates all six figures and
six tables from the archived results in approximately
13 seconds on the author's machine.

### Reproducibility verification

On 21 December 2026, the repository was cloned into a
new directory and tested using a newly created Conda
environment on macOS with Python 3.10.

The following checks were successfully completed:

- Installation using the documented requirements.
- Dependency consistency verification using `pip check`.
- Execution of `python main.py` in archived-results mode.
- Regeneration of all six figures and six tables.
- Verification that all regenerated CSV files were
  identical to their committed counterparts.
- Execution of all four notebooks from fresh kernels
  using their default settings.

The archived-results mode requires no market data
downloads or internet access after installation.

The main analysis was also recomputed in a clean clone
using the original data snapshot and frozen hyperparameters.
All eight numerical output files checked matched their
committed counterparts.
Execution on Nuvolos remains unverified.

### Original computational environment

The initial model estimation, test predictions, walk-forward
analysis and robustness checks were performed on a Linux cloud
machine with the following specifications:

- Python 3.10
- 4 CPU cores
- Approximately 3.9 GB RAM

The original execution time and package versions were not
recorded. Compatibility with the pinned dependencies was
subsequently checked using `python -m src.verify_environment`.
The corresponding results are available in
`results/environment_check.csv`.

### Final recomputation

The corrected analysis was recomputed on 11 November 2026
using the following environment:

| Resource | Specification |
|---|---|
| Processor | Apple M4 |
| RAM | 16 GB |
| Operating system | macOS |
| Python | 3.10.22 |
| Execution time | Approximately 89 minutes |
| Disk usage | Approximately 3.6 GB |

The recomputation included data preparation, pair selection,
model predictions, backtesting, robustness checks, sensitivity
analyses and external confirmation.

The original hyperparameter search was not repeated.
Previously selected hyperparameters were retained.

Execution time was estimated from output file modification
timestamps because no dedicated execution log was recorded.

### Additional requirements

- Internet access is required for downloading market data.
- The archived-results mode works offline after installation.
- Full execution in the Nuvolos workspace has not yet been
  verified.
## Data sources and licensing

### Market data

Daily stock prices, adjusted closing prices, trading volumes
and screener lists were obtained from Yahoo Finance through
the unofficial `yfinance` Python library.

- Data provider: [Yahoo Finance](https://finance.yahoo.com/)
- Library: [yfinance](https://github.com/ranaroussi/yfinance)
- Download date: 3 November 2026
- Observation period: 2010–30 October 2026

The yfinance library is distributed under the Apache 2.0
licence. The underlying market data remain subject to
Yahoo's terms of use.

Raw market data are not redistributed in this repository.
The acquisition scripts and instructions are provided
to allow independent data collection.

### Data reproducibility

The repository includes SHA-256 manifests documenting
the original data snapshot:

- `data/raw/manifest_20261103.json`
- `data/universe/screen_manifest_20261103.json`
- `data/universe/universe_manifest_20261103.json`
- `data/clean/*manifest.json`

Public versions of the following files are also provided:

- `data/universe/screen_20261103_public.csv`
- `data/universe/universe_size_filtered_public.csv`
- `results/data_reversal_scan_public.csv`

The original download used yfinance 1.3.0, while
`requirements.txt` pins version 1.8.0, corresponding
to the subsequently verified environment.

Historical market data and screener results may change
over time. Consequently, a new download may differ from
the original snapshot and produce different file hashes.

The cleaning scripts intentionally stop if previously
verified price corrections no longer match the source data.

### Data cleaning and corrections

Price corrections were checked against Nasdaq Nordic,
Investing.com and an issuer release.

The external verification files are excluded from the
repository, with their SHA-256 hashes recorded in
`config.yaml`.

The impact of these corrections is documented in
`results/before_after_comparison.csv`.

### Dual-class share benchmark

The dual-class share benchmark was compiled from company
documents, SEC filings, Nasdaq and exchange records.

The verified pairs and their corresponding sources
are available in:

- `data/dual_class_pairs.csv`
- `data/dual_class_pairs_extended.csv`
## Main results

The following results refer to the test period from
2 January 2020 to 30 September 2026, following the data
corrections and the exclusion of Swiss buyback lines.

Portfolio results are aggregated across four countries
using equal country weights.

### Pair selection

| Metric | Result |
|---|---:|
| Original verified dual-class pairs | 19 |
| Eligible pair-windows | 3,100 |
| Co-clustering rate | 96.8% |
| Chance co-clustering benchmark | 7.3% |
| GGR top-20 recovery | 61.1% |
| PCA + k-means top-20 recovery | 67.5% |

### Predictive performance

The best-performing classifier during development was
XGBoost with a 20-day holding-period cap.

- Validation ROC AUC: 0.5384
- Validation log loss: 0.6885
- Primary probability threshold: 50%

### Trading performance

Transaction costs are assumed to be 58 basis points
per completed pair trade.

| Strategy | Gross Sharpe | Net Sharpe | Break-even cost |
|---|---:|---:|---:|
| GGR distance | 0.73 | -0.31 | 39 bps |
| PCA + k-means | 1.11 | 0.09 | 59 bps |
| XGBoost filter (primary) | 1.29 | -1.14 | 30 bps |
| XGBoost filter (60% sensitivity) | 1.53 | 0.55 | 89 bps |
| Same-company pairs (exploratory) | 1.75 | 0.74 | 100 bps |

### Main findings

- PCA and k-means improve dual-class pair recovery.
- Supervised learning exhibits weak predictive performance.
- Transaction costs substantially reduce profitability.
- The primary XGBoost strategy underperforms GGR after costs.
- No strategy achieves significantly positive net mean
  performance after Holm adjustment across 81 strategies.
- The exploratory same-company strategy fails external
  confirmation in Denmark and Finland.

Detailed results are available in `results/`.
- ## Robustness checks

### Sensitivity to non-positive adjusted prices

An additional robustness check masks non-positive adjusted
prices and excludes returns spanning invalid-price intervals.

To reproduce this analysis, use a separate working copy
with the original data and frozen hyperparameters.

Remove existing computational caches and intermediate
predictions from the working copy before execution.

```bash
python -m src.build_universe_sensitivity
python main.py --stage model --allow-recompute
```

Archived results are available in
`results/sensitivity_nonpositive_prices.csv`.

The main economic conclusions remain unchanged.

### External confirmation

The exploratory same-company strategy was independently
evaluated on Danish and Finnish equities using unchanged
trading rules and transaction cost assumptions.

The confirmation criteria were specified before downloading
the additional market data.

| Metric | Result |
|---|---:|
| Number of trades | 929 |
| Gross Sharpe ratio | 0.29 |
| Net Sharpe ratio | 0.07 |
| Newey-West t-statistic | 0.21 |

The strategy failed to meet the predefined confirmation
criteria.

Detailed outputs are available in
`runs/confirmation_dkfi/results/`.

## Limitations

- Potential survivorship bias from the current-listing universe.
- Possible overlap between validation labels and test outcomes.
- Data corrections performed after the initial test.
- Daily closing prices instead of executable bid-ask prices.
- Uniform transaction cost assumptions across markets.
- Exclusion of stock borrowing fees and short-sale constraints.
- Classification targets based on gross profitability.

## Licence

The project's original source code is distributed under
the [MIT Licence](LICENSE).

This licence does not extend to third-party market data,
external documentation or third-party software.