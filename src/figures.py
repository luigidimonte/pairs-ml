"""Stage 4: figures and tables of the paper, from saved outputs only.

Reads files in results/ and runs/ (nothing is recomputed) and writes
  results/figures/fig*.pdf, fig*.png  the figures (grey scale, one message each)
  results/figures/fig*.csv            the numbers behind each figure
  results/tables/table*.csv, .md, .tex the tables of the paper (LaTeX tables need the booktabs package)
Before writing, it checks the numbers it plots against results/backtest_summary.csv.

Run from the project root:  python -m src.figures
"""
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.stages import HEADLINE  # noqa: E402
from src.utils import ROOT, load_config  # noqa: E402

RES = ROOT / "results"
FIG = RES / "figures"
TAB = RES / "tables"

SHORT = {"ggr_uncapped": "GGR distance", "pca_uncapped": "PCA + k-means",
         "ml_xgboost_20_p50": "ML filter (pre-specified: XGBoost, 20 d, 50%)",
         "pca_dualclass": "Same-company pairs (exploratory)"}
# Grey-scale encoding: each strategy has its own grey, line style and marker, so colour is never the only cue.
STYLE = {"ggr_uncapped": dict(color="0.0", ls="-", marker="o"),
         "pca_uncapped": dict(color="0.35", ls="--", marker="s"),
         "ml_xgboost_20_p50": dict(color="0.55", ls="-.", marker="^"),
         "pca_dualclass": dict(color="0.0", ls=":", marker="D")}
HATCH = {"ggr_uncapped": "", "pca_uncapped": "///", "ml_xgboost_20_p50": "...", "pca_dualclass": "xx"}
FACE = {"ggr_uncapped": "0.15", "pca_uncapped": "0.45", "ml_xgboost_20_p50": "0.7", "pca_dualclass": "0.95"}

plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
                     "legend.fontsize": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "0.88", "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "lines.linewidth": 1.6, "lines.markersize": 5, "savefig.bbox": "tight"})


def save(fig, name, data):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf", metadata={"CreationDate": None})   # no timestamp: same file on every run
    fig.savefig(FIG / f"{name}.png", dpi=200)
    plt.close(fig)
    data.to_csv(FIG / f"{name}.csv", index=False)
    print(f"written results/figures/{name}.pdf, .png, .csv")


def title(fig, main, sub, tight=False):
    """Title (the message) and subtitle (period, sample, costs) in a fixed band of 0.6 inch above the axes."""
    h = fig.get_figheight()
    top = 1 - 0.6 / h
    if tight:
        fig.tight_layout(rect=(0, 0, 1, top))
    else:
        fig.subplots_adjust(top=top)
    fig.text(0.01, 1 - 0.08 / h, main, ha="left", va="top", fontsize=10, fontweight="bold")
    fig.text(0.01, 1 - 0.32 / h, sub, ha="left", va="top", fontsize=8, color="0.25")


def summary():
    return pd.read_csv(RES / "backtest_summary.csv")


# ---------------------------------------------------------------- figures

def fig1_recovery():
    d = pd.read_csv(RES / "pca_recovery_by_pair.csv").sort_values(["country", "same_cluster"], ascending=[False, True])
    d["label"] = d.country + "  " + d.pair
    y = np.arange(len(d))
    fig, ax = plt.subplots(figsize=(6.3, 5.6))
    series = [("same_cluster", "Both shares in the same cluster", dict(marker="o", color="0.0", ms=6)),
              ("selected_pca_kmeans", "Pair selected by PCA + k-means (top 20)", dict(marker="s", color="0.45", ms=5)),
              ("selected_ggr", "Pair selected by GGR distance (top 20)", dict(marker="^", mfc="white", color="0.0", ms=6)),
              ("chance_same_cluster", "Chance: two random stocks in the same cluster", dict(marker="x", color="0.4", ms=5))]
    for col, lab, kw in series:
        ax.plot(100 * d[col], y, ls="none", label=lab, **kw)
    ax.set_yticks(y, d.label)
    ax.set_xlim(-2, 102)
    ax.set_xlabel("Share of formation windows (%)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.4, -0.08), ncol=2, frameon=False)
    title(fig, "Dual-class pairs are recovered far more often than chance",
          "19 verified pairs, monthly formation windows 2010-2026 in which both shares are eligible; "
          "selection only, no costs")
    save(fig, "fig1_recovery_by_pair",
         d[["country", "pair", "windows_both_eligible", "same_cluster", "selected_pca_kmeans", "selected_ggr",
            "chance_same_cluster"]])


def fig2_sharpe_vs_cost(cost_anchor):
    s = summary().query("period == 'test' and strategy in @HEADLINE")
    daily = pd.read_csv(RES / "backtest_daily_test.csv")
    fig, ax = plt.subplots(figsize=(6.3, 4.3))
    rows, zero = [], {}
    for k in HEADLINE:
        g = s[s.strategy == k].sort_values("cost_bps")
        be = g.break_even_bps.iloc[0]
        dk = daily[daily.strategy == k]
        # cost at which the mean daily net return, hence the net Sharpe ratio, is zero: mean gross / mean entries
        zero[k] = 1e4 * dk.gross_return.mean() / dk.entries.mean()
        ax.plot(g.cost_bps, g.sharpe, label=f"{SHORT[k]}; break-even {be:.0f} bps", **STYLE[k])
        rows += [{"strategy": k, "cost_bps": c, "sharpe_net": v, "break_even_bps": be,
                  "cost_at_zero_sharpe_bps": zero[k]} for c, v in zip(g.cost_bps, g.sharpe)]
    ax.axhline(0, color="0.3", lw=0.8)
    ax.axvline(cost_anchor, color="0.3", lw=0.8, ls=(0, (2, 2)))
    ax.text(cost_anchor + 1, ax.get_ylim()[1] * 0.97, f"{cost_anchor} bps anchor\n(Do and Faff, 2012)",
            va="top", fontsize=7.5, color="0.25")
    ax.set_xlabel("Cost per complete pairs trade (bps of the capital in one leg)")
    ax.set_ylabel("Annualised Sharpe ratio, net")
    ax.legend(loc="lower left", frameon=False)
    title(fig, "Net Sharpe ratios fall with costs; at 58 bps only the exploratory strategy is clearly above zero",
          "Test period 2020-2026, four countries pooled with equal weights; "
          "break-even cost = mean gross P&L per trade")
    be_ggr = s.query("strategy == 'ggr_uncapped'").break_even_bps.iloc[0]
    fig.subplots_adjust(bottom=0.27)
    fig.text(0.01, 0.01,
             "Note: the break-even cost is a simple mean over trades, while the Sharpe ratio is computed on the daily "
             "portfolio return, in which\neach trade weighs by its share of capital (equal weights over selected pairs, averaged over "
             "the overlapping monthly portfolios and equally\nover countries). The two weightings differ, so the net "
             f"Sharpe ratio is zero at a slightly different cost (GGR: break-even {be_ggr:.0f} bps,\n"
             f"net Sharpe zero at about {zero['ggr_uncapped']:.0f} bps).",
             ha="left", va="bottom", fontsize=7, color="0.25")
    save(fig, "fig2_sharpe_vs_cost", pd.DataFrame(rows))


def fig3_sharpe_by_year(cost_anchor):
    d = pd.read_csv(RES / "robustness_by_year.csv").query("cost_bps == @cost_anchor and strategy in @HEADLINE")
    years = sorted(d.year.unique())
    w = 0.2
    fig, ax = plt.subplots(figsize=(6.3, 3.6))
    for i, k in enumerate(HEADLINE):
        g = d[d.strategy == k].set_index("year").reindex(years)
        ax.bar(np.arange(len(years)) + (i - 1.5) * w, g.sharpe, w * 0.92, label=SHORT[k], color=FACE[k],
               edgecolor="0.0", linewidth=0.6, hatch=HATCH[k])
    ax.axhline(0, color="0.0", lw=0.8)
    ax.set_xticks(np.arange(len(years)), [f"{y}" if y < 2026 else "2026\n(Jan-Oct)" for y in years])
    ax.set_ylabel(f"Annualised Sharpe ratio, net of {cost_anchor} bps")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=False)
    title(fig, "Net results vary strongly from year to year",
          f"Test period 2020-2026 by calendar year, four countries pooled, {cost_anchor} bps per trade")
    save(fig, "fig3_sharpe_by_year", d[["strategy", "year", "n_days", "ann_mean", "sharpe"]])


def fig4_corrections():
    b = pd.read_csv(RES / "before_after_comparison.csv").query("period == 'test' and strategy in @HEADLINE")
    stages_ = [("before", "Before\ncorrections"), ("no_filter", "Data corrections\nonly"),
               ("after", "Corrections and\nsecond-line filter\n(final)")]
    fig, ax = plt.subplots(figsize=(6.3, 3.8))
    rows = []
    for k in HEADLINE:
        g = b[b.strategy == k].set_index("variant")
        xs = [i for i, (v, _) in enumerate(stages_) if v in g.index]
        ys = [g.loc[v, "net58"] for v, _ in stages_ if v in g.index]
        st = STYLE[k]
        ax.plot(xs, ys, color=st["color"], ls=st["ls"], marker=st["marker"], label=SHORT[k])
        ax.annotate(f"{ys[-1]:.2f}", (xs[-1], ys[-1]), xytext=(6, 0), textcoords="offset points", va="center",
                    fontsize=7.5)
        rows += [{"strategy": k, "variant": v, "net_sharpe_58bps": g.loc[v, "net58"], "trades": g.loc[v, "trades"]}
                 for v, _ in stages_ if v in g.index]
    ax.axhline(0, color="0.3", lw=0.8)
    ax.set_xticks(range(3), [s[1] for s in stages_])
    ax.set_xlim(-0.3, 2.45)
    ax.set_ylabel("Annualised Sharpe ratio, net of 58 bps")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower left", frameon=False)
    title(fig, "The data corrections and the second-line filter lowered every headline result",
          "Test period 2020-2026, four countries pooled, 58 bps per trade; "
          "the ML strategy was not run with the data corrections only")
    save(fig, "fig4_effect_of_corrections", pd.DataFrame(rows))


def fig5_ml_power():
    d = pd.read_csv(RES / "ml_best_by_model.csv")
    names = {"logistic": "Logistic", "tree": "Decision tree", "xgboost": "XGBoost", "neural_net": "Neural net",
             "gaussian_process": "Gaussian proc."}
    order = list(names)
    hmark = {5: dict(marker="o", mfc="white"), 10: dict(marker="s", mfc="0.5"), 20: dict(marker="D", mfc="0.0")}
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 3.8))
    for ax, col, ref, lab, reflab, va in [(axes[0], "auc", 0.5, "AUC (higher is better)", "chance (0.5)", "bottom"),
                                          (axes[1], "log_loss", np.log(2), "Log loss (lower is better)",
                                           "coin flip (ln 2 = 0.693)", "top")]:
        for j, h in enumerate((5, 10, 20)):
            g = d[d.horizon == h].set_index("model").reindex(order)
            ax.plot(np.arange(len(order)) + (j - 1) * 0.18, g[col], ls="none", color="0.0", ms=5,
                    label=f"horizon {h} days", **hmark[h])
        ax.axhline(ref, color="0.3", lw=0.8, ls=(0, (2, 2)))
        ax.text(-0.45, ref, reflab, fontsize=7, va=va, ha="left", color="0.25")
        ax.set_xticks(range(len(order)), [names[m] for m in order], rotation=30, ha="right")
        ax.set_ylabel(lab)
        ax.grid(axis="x", visible=False)
    fig.subplots_adjust(wspace=0.4, bottom=0.27)
    axes[0].legend(loc="upper center", bbox_to_anchor=(1.2, -0.3), ncol=3, frameon=False)
    title(fig, "The ML filter has little predictive power",
          "Development period, walk-forward out of fold (validation years 2013-2019), selected hyperparameters; "
          "no costs")
    save(fig, "fig5_ml_predictive_power", d[["model", "horizon", "params", "auc", "log_loss", "folds"]])


def fig6_cumulative(cost_anchor):
    d = pd.read_csv(RES / "backtest_daily_test.csv", parse_dates=["date"])
    col = f"net_return_{cost_anchor}bps"
    s = summary().query("period == 'test' and cost_bps == @cost_anchor")
    fig, ax = plt.subplots(figsize=(6.3, 3.8))
    out = []
    for k in HEADLINE:
        g = d[d.strategy == k].sort_values("date")
        ref = s[s.strategy == k].iloc[0]
        if not np.isclose(g[col].mean() * 252, ref.ann_mean, rtol=0, atol=1e-12) or len(g) != ref.n_days:
            raise SystemExit(f"{k}: daily series does not match backtest_summary.csv")
        cum = 100 * g[col].cumsum()
        ax.plot(g.date, cum, color=STYLE[k]["color"], ls=STYLE[k]["ls"], lw=1.3, label=SHORT[k])
        ax.annotate(f"{cum.iloc[-1]:.1f}%", (g.date.iloc[-1], cum.iloc[-1]), xytext=(4, 0),
                    textcoords="offset points", va="center", fontsize=7.5)
        out.append(pd.DataFrame({"date": g.date.dt.date, "strategy": k, col: g[col], "cumulative_sum_pct": cum}))
    ax.axhline(0, color="0.3", lw=0.8)
    ax.set_ylabel("Cumulative net return (%, sum of daily returns)")
    ax.legend(loc="lower left", frameon=False)
    title(fig, "Net of costs, only the exploratory same-company strategy accumulates a clear gain",
          f"Test period 2020-01-02 to 2026-09-30, four countries pooled with equal weights, {cost_anchor} bps per trade")
    save(fig, "fig6_cumulative_net_return", pd.concat(out, ignore_index=True))


# ---------------------------------------------------------------- tables

def write_table(df, name, floatfmt="{:.2f}"):
    TAB.mkdir(parents=True, exist_ok=True)
    df.to_csv(TAB / f"{name}.csv", index=False)
    cells = df.map(lambda v: floatfmt.format(v) if isinstance(v, float) and not np.isnan(v)
                   else ("" if isinstance(v, float) else str(v)))
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(r) + " |" for r in cells.to_numpy()]
    (TAB / f"{name}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    tex = ["\\begin{tabular}{l" + "r" * (len(df.columns) - 1) + "}", "\\toprule",
           " & ".join(latex_escape(c) for c in df.columns) + " \\\\", "\\midrule"]
    tex += [" & ".join(latex_escape(v) for v in r) + " \\\\" for r in cells.to_numpy()]
    tex += ["\\bottomrule", "\\end{tabular}"]
    (TAB / f"{name}.tex").write_text("% requires \\usepackage{booktabs}\n" + "\n".join(tex) + "\n", encoding="utf-8")
    print(f"written results/tables/{name}.csv, .md, .tex")


def latex_escape(s):
    s = str(s).replace("\\", "\\textbackslash{}")
    for a, b in [("&", "\\&"), ("%", "\\%"), ("$", "\\$"), ("#", "\\#"), ("_", "\\_"), ("{", "\\{"),
                 ("}", "\\}"), ("~", "\\textasciitilde{}"), ("^", "\\textasciicircum{}")]:
        s = s.replace(a, b)
    return s.replace("\\textbackslash\\{\\}", "\\textbackslash{}")


def tables(cost_anchor):
    s = summary().query("period == 'test'")
    strategies = {"ggr_uncapped": "GGR distance", "pca_uncapped": "PCA + k-means",
                  "ml_xgboost_20_p50": "ML, pre-specified (XGBoost, 20 d, 50%)",
                  "mlwf_xgboost_20_p50": "ML, same, refitted every year",
                  "ml_xgboost_20_p60": "ML, sensitivity (XGBoost, 20 d, 60%)",
                  "pca_dualclass": "Same-company pairs only (exploratory)"}
    rows = []
    for k, lab in strategies.items():
        g0 = s.query("strategy == @k and cost_bps == 0").iloc[0]
        g1 = s.query("strategy == @k and cost_bps == @cost_anchor").iloc[0]
        rows.append({"Strategy": lab, "Sharpe gross": g0.sharpe, f"Sharpe net {cost_anchor} bps": g1.sharpe,
                     "Newey-West t (net)": g1.t_newey_west, "Break-even (bps)": round(g0.break_even_bps),
                     "Trades": int(g0.n_trades)})
    write_table(pd.DataFrame(rows), "table1_backtest_test")

    r = pd.read_csv(RES / "recovery_extended_summary.csv")
    r = pd.DataFrame({"Set of pairs": r.set, "Pairs": r.pairs, "Pair-windows": r.pair_windows,
                      "Same cluster (%)": 100 * r.same_cluster, "Chance (%)": 100 * r.chance_same_cluster,
                      "Selected, PCA + k-means (%)": 100 * r.selected_pca_kmeans,
                      "Selected, GGR (%)": 100 * r.selected_ggr})
    write_table(r, "table2_recovery", "{:.0f}")

    m = pd.read_csv(RES / "ml_best_by_model.csv")
    m = pd.DataFrame({"Model": m.model, "Horizon (days)": m.horizon, "Hyperparameters": m.params,
                      "Log loss": m.log_loss, "AUC": m.auc})
    write_table(m, "table3_ml_predictive_power", "{:.4f}")

    b = pd.read_csv(RES / "robustness_bootstrap.csv").query("cost_bps == @cost_anchor")
    b = pd.DataFrame({"Strategy": b.strategy.map(lambda k: strategies.get(k, k)), "Sharpe net": b.sharpe,
                      "95% CI low": b.ci_low, "95% CI high": b.ci_high, "Difference vs GGR": b.diff_vs_ggr,
                      "Diff. CI low": b.diff_ci_low, "Diff. CI high": b.diff_ci_high})
    write_table(b, "table4_bootstrap_net")

    c = pd.read_csv(RES / "before_after_comparison.csv").query("period == 'test' and strategy in @HEADLINE")
    c = c.pivot(index="strategy", columns="variant", values="net58").reindex(list(HEADLINE))
    c = pd.DataFrame({"Strategy": [strategies[k] for k in c.index], "Before": c["before"].to_numpy(),
                      "Data corrections only": c["no_filter"].to_numpy(),
                      "Corrections and second-line filter (final)": c["after"].to_numpy()})
    write_table(c, "table5_effect_of_corrections")

    k3 = ["ggr_uncapped", "pca_uncapped", "pca_dualclass"]
    f = pd.read_csv(ROOT / "runs" / "confirmation_dkfi" / "results" / "backtest_summary.csv").query("period == 'test'")
    rows = []
    for k in k3:
        g0 = f.query("strategy == @k and cost_bps == 0").iloc[0]
        g1 = f.query("strategy == @k and cost_bps == @cost_anchor").iloc[0]
        rows.append({"Strategy": strategies[k], "Sharpe gross": g0.sharpe, f"Sharpe net {cost_anchor} bps": g1.sharpe,
                     "Newey-West t (net)": g1.t_newey_west, "Break-even (bps)": round(g0.break_even_bps),
                     "Trades": int(g0.n_trades)})
    write_table(pd.DataFrame(rows), "table6_confirmation_dk_fi")


def main():
    cost = load_config()["backtest"]["cost_anchor_bps"]
    fig1_recovery()
    fig2_sharpe_vs_cost(cost)
    fig3_sharpe_by_year(cost)
    fig4_corrections()
    fig5_ml_power()
    fig6_cumulative(cost)
    tables(cost)


if __name__ == "__main__":
    main()
