# Dual-Class Shares as Ground Truth for Machine-Learning Pairs Trading

Advanced Data Analytics, UNIL. Author: Luigi Paolo Dimonte.

## Question
Can machine learning select stock pairs that move together, as shown by recovering dual-class share pairs,
and does trading on its predictions of spread reversion beat the classic pairs-trading rule of
Gatev, Goetzmann and Rouwenhorst (2006) after costs?

## Structure
- `config.yaml`: every parameter, each tagged as sourced, choice or to-do
- `src/`: all logic (data, selection, benchmark, models, backtest)
- `notebooks/`: thin notebooks that call `src/` and show results
- `data/`: raw and clean data (git-ignored) and the verified pairs list
- `results/`: tables and figures

## How to run
To be completed once the pipeline exists (one command: `python run_all.py`).

## Status
Step 0 of 7: setup.
