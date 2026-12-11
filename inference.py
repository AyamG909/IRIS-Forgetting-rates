"""
Inference + misspecification check for the within-cell (clean) fit. AIC alone is not an argument, so:
 (1) refits the three models on DEV exactly as fit_clean.py does;
 (2) computes each CELL's log-likelihood under each model and bootstraps the per-cell differences over cells
     (clustered Vuong-style comparison) -> confidence intervals for "heterogeneity vs single rate" and "gamma vs lognormal";
 (3) checks the fitted curve against the data non-parametrically: observed vs predicted recall by overdueness.
Caveat printed below: the bootstrap holds the fitted parameters fixed, so it reflects sampling variation across cells,
not parameter uncertainty.   Usage: python3 inference.py v3.csv
"""
import sys, numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import fit_clean as FC
from fit_clean import Rgrid, LX, nll, MIN_CARDS, MIN_DELAYS
from fit_models import split_of
from runlog import log_run

SEED = 20261008
MODELS = [("single", [[]]), ("gamma", [[np.log(0.5)], [np.log(2.0)], [np.log(8.0)]]),
          ("lognorm", [[np.log(0.7)], [np.log(1.5)], [np.log(2.5)]])]

def pieces(par, model, cell, t, n, s, ncell):
    """returns per-(cell,row) loglik at the profiled theta_c, plus theta_c and predicted p"""
    i = 1 if model != "single" else 0
    shape = np.exp(par[0]) if model != "single" else None
    A, B = expit(par[i]), expit(par[i+1])
    TH = FC.TH                                                     # read live: robust.py widens this grid
    R = np.interp(np.log(np.maximum(np.outer(TH, t), 1e-12)), LX, Rgrid(model, shape), left=1.0, right=0.0)
    p = np.clip(A*R + B*(1-R), 1e-9, 1-1e-9)
    ll = s*np.log(p) + (n-s)*np.log1p(-p)
    tot = np.empty((len(TH), ncell))
    for j in range(len(TH)): tot[j] = np.bincount(cell, weights=ll[j], minlength=ncell)
    best = tot.argmax(axis=0)
    return ll[best[cell], np.arange(len(t))], TH[best], p[best[cell], np.arange(len(t))]

def main(path):
    df = pd.read_csv(path, dtype={"learn_seq": str}).fillna({"learn_seq": ""})
    df = df[df.elapsed_days >= 1].copy()
    df = df[df.user.map(split_of) == "dev"]
    df["cell"] = df.user + "|" + df.learn_seq + "|" + df.n_learn_days.astype(str)
    g = df.groupby("cell").agg(n=("recalled", "size"), nd=("elapsed_days", "nunique"))
    df = df[df.cell.isin(g[(g.n >= MIN_CARDS) & (g.nd >= MIN_DELAYS)].index)]
    sched = df.groupby("cell").elapsed_days.agg(lambda x: x.mode().iat[0]).rename("sched")
    a = df.groupby(["cell", "elapsed_days"]).recalled.agg(["size", "sum"]).reset_index().join(sched, on="cell")
    a["overdue"] = a.elapsed_days - a.sched
    codes, uniq = pd.factorize(a.cell)
    t, n, s = a.elapsed_days.values.astype(float), a["size"].values.astype(float), a["sum"].values.astype(float)
    nc = len(uniq); print(f"DEV: cells {nc}  cards {int(n.sum())}  rows {len(a)}\n")

    fitpar, cellll, pred = {}, {}, {}
    for model, starts in MODELS:
        best = None
        for st in starts:
            r = minimize(nll, np.r_[st, logit(0.95), logit(0.15)], args=(model, codes, t, n, s, nc),
                         method="Nelder-Mead", options=dict(xatol=1e-4, fatol=1e-6, maxiter=2000, maxfev=2000))
            if best is None or r.fun < best.fun: best = r
        fitpar[model] = best.x
        rowll, theta, p = pieces(best.x, model, codes, t, n, s, nc)
        cellll[model] = np.bincount(codes, weights=rowll, minlength=nc); pred[model] = p
        sh = "" if model == "single" else (f"k={np.exp(best.x[0]):.3f} " if model == "gamma" else f"sigma={np.exp(best.x[0]):.3f} ")
        i = 1 if model != "single" else 0
        print(f"  {model:8s} -logL {best.fun:10.1f}  {sh}A={expit(best.x[i]):.3f} B={expit(best.x[i+1]):.3f}"
              f"  theta_c: median {np.median(theta):.4f}/d  10-90% {np.percentile(theta,10):.4f}-{np.percentile(theta,90):.4f}")

    rng = np.random.default_rng(SEED)
    print("\nBootstrap over cells (2000 resamples), total log-likelihood difference:")
    for lab, m1, m2 in [("heterogeneity (lognorm) - single", "lognorm", "single"), ("lognorm - gamma", "lognorm", "gamma")]:
        d = cellll[m1] - cellll[m2]
        draws = np.array([d[rng.integers(0, nc, nc)].sum() for _ in range(2000)])
        lo, hi = np.percentile(draws, [2.5, 97.5])
        print(f"  {lab:34s} {d.sum():+9.1f}   95% CI [{lo:+9.1f}, {hi:+9.1f}]   cells favouring: {(d>0).mean():.1%}")
    print("  (positive = first model better; CI excluding 0 = difference is not driven by a few cells)")

    print("\nMisspecification check -- observed vs predicted recall by overdueness (lognorm fit):")
    a["obs"] = s / n; a["p"] = pred["lognorm"]
    b = pd.cut(a.overdue, [-100000,-1,0,1,3,7,14,30,100000], labels=["early","on time","1","2-3","4-7","8-14","15-30","31+"])
    out = a.groupby(b, observed=True).apply(lambda x: pd.Series({
        "observed": np.average(x.obs, weights=x["size"]), "predicted": np.average(x.p, weights=x["size"]),
        "cards": int(x["size"].sum())}), include_groups=False)
    out["obs - pred"] = out.observed - out.predicted
    print(out.round(4).to_string())
    log_run(script=__file__, seed=SEED, data=path, note="clustered bootstrap + misspecification check (dev only)")

if __name__ == "__main__":
    if len(sys.argv) < 2: sys.exit(__doc__)
    main(sys.argv[1])
