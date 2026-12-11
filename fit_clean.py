"""
THE ESTIMATE. Fits the forgetting model using only variation the scheduler did not choose.
Model:  P(recall | card i in cell c, delay t) = A*R(theta_c * t) + B*(1 - R(theta_c * t))
  cell c = (user, learning rating sequence, number of learning days)  -> scheduled interval ~fixed inside a cell
  theta_c = that cell's own rate level (a free nuisance parameter per cell)  -> absorbs ALL between-cell difficulty/user effects,
            so the SHAPE parameter below is identified only from how recall varies with delay WITHIN a cell.
  R(x) = E[exp(-nu x)] with nu >= 0, E[nu] = 1  (scale is in theta_c, so F fixes only the SHAPE of the rate distribution)
     single   : nu == 1            R(x) = exp(-x)                 no heterogeneity
     gamma    : nu ~ Gamma(k, k)   R(x) = (1 + x/k)^(-k)          <- the mixture -> power-law result
     lognorm  : nu ~ LN(-s^2/2, s) R(x) numeric on a log grid
theta_c is profiled out on a grid (concentrated likelihood), so only (shape, A, B) are searched.
Usage: python3 fit_clean.py v3.csv      (DEV users only; add --all to use every user)
"""
import sys, numpy as np, pandas as pd
from scipy import stats
from scipy.optimize import minimize
from scipy.special import expit, logit
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from fit_models import split_of
from runlog import log_run

MIN_CARDS, MIN_DELAYS = 30, 3
LX = np.linspace(np.log(1e-6), np.log(1e5), 1200)                  # grid for R(x)
U = np.linspace(-9, 9, 400)                                        # grid for log nu (lognormal case)
TH = np.exp(np.linspace(np.log(1e-4), np.log(5.0), 90))            # grid for theta_c

def Rgrid(model, p):
    x = np.exp(LX)
    if model == "single":  return np.exp(-x)
    if model == "gamma":   k = p; return (1.0 + x / k) ** (-k)
    s = p; lw = stats.norm.logpdf(U, -s*s/2, s); w = np.exp(lw - lw.max()); w /= w.sum()
    return np.exp(-np.outer(x, np.exp(U))) @ w

def nll(par, model, cell, t, n, s, ncell):
    i = 0
    shape = np.exp(par[0]) if model != "single" else None
    if model != "single": i = 1
    A, B = expit(par[i]), expit(par[i+1])
    Rg = Rgrid(model, shape)
    x = np.outer(TH, t)                                            # (theta, row)
    R = np.interp(np.log(np.maximum(x, 1e-12)), LX, Rg, left=1.0, right=0.0)
    p = np.clip(A*R + B*(1-R), 1e-9, 1-1e-9)
    ll = s*np.log(p) + (n-s)*np.log1p(-p)                          # (theta, row)
    tot = np.empty((len(TH), ncell))
    for j in range(len(TH)):                                       # sum rows within each cell
        tot[j] = np.bincount(cell, weights=ll[j], minlength=ncell)
    return -tot.max(axis=0).sum()                                  # profile theta_c out

def main(path, use_all=False):
    df = pd.read_csv(path, dtype={"learn_seq": str}).fillna({"learn_seq": ""})
    df = df[df.elapsed_days >= 1].copy()
    if not use_all: df = df[df.user.map(split_of) == "dev"]
    df["cell"] = df.user + "|" + df.learn_seq + "|" + df.n_learn_days.astype(str)
    g = df.groupby("cell").agg(n=("recalled", "size"), nd=("elapsed_days", "nunique"))
    df = df[df.cell.isin(g[(g.n >= MIN_CARDS) & (g.nd >= MIN_DELAYS)].index)]
    a = df.groupby(["cell", "elapsed_days"]).recalled.agg(["size", "sum"]).reset_index()
    codes, uniq = pd.factorize(a.cell)
    t, n, s = a.elapsed_days.values.astype(float), a["size"].values.astype(float), a["sum"].values.astype(float)
    print(f"cells {len(uniq)}   cards {int(n.sum())}   (cell,delay) rows {len(a)}")
    out = {}
    for model, starts in [("single", [[]]), ("gamma", [[np.log(0.5)], [np.log(2.0)], [np.log(8.0)]]),
                          ("lognorm", [[np.log(0.7)], [np.log(1.5)], [np.log(2.5)]])]:
        best = None
        for st in starts:
            x0 = np.r_[st, logit(0.95), logit(0.15)]
            r = minimize(nll, x0, args=(model, codes, t, n, s, len(uniq)), method="Nelder-Mead",
                         options=dict(xatol=1e-4, fatol=1e-6, maxiter=2000, maxfev=2000))
            if best is None or r.fun < best.fun: best = r
        k = len(best.x) + len(uniq)                                # shared params + one theta per cell
        out[model] = (best, 2*best.fun + 2*k)
        sh = "" if model == "single" else (f"k={np.exp(best.x[0]):.3f}  " if model == "gamma" else f"sigma={np.exp(best.x[0]):.3f}  ")
        j = 0 if model == "single" else 1
        print(f"  {model:8s} -logL {best.fun:10.1f}   AIC {out[model][1]:10.1f}   {sh}A={expit(best.x[j]):.3f} B={expit(best.x[j+1]):.3f}")
    bm = min(out, key=lambda m: out[m][1])
    print(f"\nbest by AIC: {bm}")
    for m in out: print(f"  AIC({m}) - AIC({bm}) = {out[m][1]-out[bm][1]:+.1f}")
    log_run(script=path and __file__, seed=0, data=path, note="within-cell (clean) model fit" + (" ALL users" if use_all else " dev only"))

if __name__ == "__main__":
    if len(sys.argv) < 2: sys.exit(__doc__)
    main(sys.argv[1], "--all" in sys.argv)
