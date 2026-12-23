"""AI assistance (ChatGPT): reformat the six archived results tables for the report.
No statistical calculations or source values are changed; only display rounding,
shortened labels and a pivot of the classifier metrics are applied.
Run from this directory, or specify --inputs ../results/tables in the repository.
"""
from pathlib import Path
import csv
import argparse

ROOT = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument('--inputs', type=Path, default=ROOT / 'table_inputs')
args = parser.parse_args()
OUT = ROOT / 'tables'
OUT.mkdir(exist_ok=True)

def read(n):
    path = next(args.inputs.glob(f'table{n}_*.csv'))
    with path.open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))

def fmt(x, n=2):
    return f'{float(x):.{n}f}' if x else '--'

def count(x):
    return f'{int(float(x)):,}'

def interval(a,b):
    return rf'$[{fmt(a)},\,{fmt(b)}]$' if a and b else '--'

def strategy(x):
    if x.startswith('GGR'): return 'GGR'
    if x.startswith('PCA'): return 'PCA + k-means'
    if x.startswith('Same-company'): return 'Same-company (expl.)'
    if 'refitted' in x: return 'ML50, annual refit'
    if '60%' in x: return 'ML60 (sensitivity)'
    if '50%' in x: return 'ML50 (primary)'
    raise ValueError(x)

def write(n, cols, headers, rows):
    with (OUT / f'table{n}.tex').open('w', encoding='utf-8') as f:
        f.write('% Generated from archived CSV by report_tables.py.\n')
        f.write('\\begin{tabular}{'+cols+'}\n\\toprule\n')
        f.write(' & '.join(headers)+r' \\'+'\n\\midrule\n')
        for r in rows:
            f.write(' & '.join(r)+r' \\'+'\n')
        f.write('\\bottomrule\n\\end{tabular}\n')

for n in (1,6):
    write(n,'lrrrrr',['Strategy','Gross SR','Net SR','$t$ (net)','BE (bps)','Trades'],[
        [strategy(r['Strategy']),fmt(r['Sharpe gross']),fmt(r['Sharpe net 58 bps']),fmt(r['Newey-West t (net)']),count(r['Break-even (bps)']),count(r['Trades'])] for r in read(n)])
labels=['Original 19','Added 37 (biased)','All 56','Excl. foreign listing']
write(2,'lrrrrrr',['Set','Pairs','Pair-windows','Cluster','Chance','PCA','GGR'],[
    [label,count(r['Pairs']),count(r['Pair-windows']),fmt(r['Same cluster (%)'],1),fmt(r['Chance (%)'],1),fmt(r['Selected, PCA + k-means (%)'],1),fmt(r['Selected, GGR (%)'],1)] for label,r in zip(labels,read(2))])
models={'logistic':'Logistic','tree':'Decision tree','xgboost':'XGBoost','neural_net':'Neural network','gaussian_process':'Gaussian process'}
rows=read(3)
lookup={(r['Model'],int(r['Horizon (days)'])):r for r in rows}
write(3,'lrrrrrr',['Model','LL 5','AUC 5','LL 10','AUC 10','LL 20','AUC 20'],[
    [label]+[fmt(lookup[m,h][key],4) for h in (5,10,20) for key in ('Log loss','AUC')] for m,label in models.items()])
write(4,'lrrrr',['Strategy','Net SR','95\\% CI','$\\Delta$ vs GGR','95\\% CI of $\\Delta$'],[
    [strategy(r['Strategy']),fmt(r['Sharpe net']),interval(r['95% CI low'],r['95% CI high']),fmt(r['Difference vs GGR']),interval(r['Diff. CI low'],r['Diff. CI high'])] for r in read(4)])
write(5,'lrrr',['Strategy','Before','Price fixes only','Final'],[
    [strategy(r['Strategy']),fmt(r['Before']),fmt(r['Data corrections only']),fmt(r['Corrections and second-line filter (final)'])] for r in read(5)])
