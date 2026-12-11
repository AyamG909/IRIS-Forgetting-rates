"""
WITHIN-CELL FIT ON A LARGE SAMPLE, ONE MODEL PER INVOCATION.

Why this exists: the headline within-cell fit (robust.py) runs on 49 development users,
468 cells, 195,162 cards. This repeats the SAME likelihood on a much larger set of users
so the heterogeneity conclusion can be checked at scale. Each model is fitted in its own
run and appended to a JSON file, because one process cannot finish inside the available
time slice.

The likelihood is fit_clean.nll, unchanged, with robust.py's widened theta grid, so the
numbers are directly comparable with the headline fit. Starting values are the fitted
DEV parameters, which is a declared choice: it makes convergence quick, and a second
start from a different point can be run with --start2 to check it is not a local optimum.

SCOPE WARNING. The 400 disjoint users were already seen in descriptive analysis, so a fit
on them is a ROBUSTNESS CHECK AT SCALE, not a confirmatory test. The pre-registered
confirmatory test is robust.py --confirm on the 51 held-out users.

Usage:
    python3 fit_big.py v3_400new.csv single
    python3 fit_big.py v3_400new.csv gamma
    python3 fit_big.py v3_400new.csv lognorm      [--start2]  [--out fit_big_results.json]
"""
import sys, os, json, time
import numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fit_clean as FC
from fit_clean import MIN_CARDS, MIN_DELAYS
from runlog import log_run

# robust.py's widened grid, so results line up with the headline fit
FC.TH = np.exp(np.linspace(np.log(1e-7), np.log(20.0), 140))

# fitted DEV parameters (robust.py, widened grid) used as starting values
DEV_START = {
    "single":  [logit(0.981), logit(0.355)],
    "gamma":   [np.log(0.232), logit(0.993), logit(0.001)],
    "lognorm": [np.log(1.800), logit(0.995), logit(0.222)],
}
ALT_START = {
    "single":  [logit(0.95), logit(0.15)],
    "gamma":   [np.log(1.0), logit(0.95), logit(0.15)],
    "lognorm": [np.log(1.0), logit(0.95), logit(0.15)],
}


def build(path):
    df = pd.read_csv(path, dtype={"learn_seq": str}).fillna({"learn_seq": ""})
    df = df[df.elapsed_days >= 1].copy()
    df["cell"] = df.user + "|" + df.learn_seq + "|" + df.n_learn_days.astype(str)
    g = df.groupby("cell").agg(n=("recalled", "size"), nd=("elapsed_days", "nunique"))
    df = df[df.cell.isin(g[(g.n >= MIN_CARDS) & (g.nd >= MIN_DELAYS)].index)]
    a = df.groupby(["cell", "elapsed_days"]).recalled.agg(["size", "sum"]).reset_index()
    codes, uniq = pd.factorize(a.cell)
    return (codes, a.elapsed_days.values.astype(float), a["size"].values.astype(float),
            a["sum"].values.astype(float), len(uniq), len(a))


def main(path, model, alt=False, out="fit_big_results.json", maxfev=700):
    codes, t, n, s, nc, nrows = build(path)
    print(f"{path}  model={model}  cells {nc:,}  cards {int(n.sum()):,}  rows {nrows:,}")
    x0 = np.array((ALT_START if alt else DEV_START)[model], dtype=float)
    t0 = time.time()
    r = minimize(FC.nll, x0, args=(model, codes, t, n, s, nc), method="Nelder-Mead",
                 options=dict(xatol=1e-4, fatol=1e-6, maxiter=maxfev, maxfev=maxfev))
    el = time.time() - t0
    i = 0 if model == "single" else 1
    rec = dict(data=path, model=model, start="alt" if alt else "dev",
               nll=float(r.fun), nfev=int(r.nfev), converged=bool(r.success),
               message=str(r.message), secs=round(el, 1), cells=nc, cards=int(n.sum()),
               rows=nrows, A=float(expit(r.x[i])), B=float(expit(r.x[i+1])),
               shape=(None if model == "single" else float(np.exp(r.x[0]))),
               x=[float(v) for v in r.x])
    print(f"  -logL {r.fun:,.1f}   nfev {r.nfev}   converged={r.success}   {el:.0f}s")
    print(f"  A={rec['A']:.3f}  B={rec['B']:.3f}" +
          ("" if model == "single" else f"  shape={rec['shape']:.3f}"))
    allr = json.load(open(out)) if os.path.exists(out) else []
    allr.append(rec)
    json.dump(allr, open(out, "w"), indent=1)
    print(f"  appended to {out}  ({len(allr)} records)")
    log_run(script=__file__, seed=0, data=path,
            note=f"within-cell fit at scale [{model}, {'alt' if alt else 'dev'} start] "
                 f"cells={nc} cards={int(n.sum())} nll={r.fun:.1f} converged={r.success}",
            outputs=[out])


if __name__ == "__main__":
    if len(sys.argv) < 3: sys.exit(__doc__)
    o = "fit_big_results.json"
    if "--out" in sys.argv: o = sys.argv[sys.argv.index("--out") + 1]
    main(sys.argv[1], sys.argv[2], "--start2" in sys.argv, o)
