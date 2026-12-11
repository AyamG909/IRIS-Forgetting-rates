"""
Robustness pass on the within-cell fit. Three things the inference run flagged:
 (1) theta_c was piling up on the bottom of its grid (10th pct = 1e-4 = the grid floor) -> grid widened, boundary count printed;
 (2) the clustered CI for heterogeneity-vs-single straddled 0 -> report P(bootstrap draw > 0), which is the informative number;
 (3) the fit under-predicted recall at long overdueness (+0.084 at 31+ days) -> refit with long-overdue cards removed,
     to see whether the heterogeneity conclusion depends on the badly-fitted tail.
Usage: python3 robust.py v3.csv            (DEVELOPMENT users only)
       python3 robust.py v3.csv --confirm  (HELD-OUT confirmation users; one pre-registered run only)
"""
import sys, numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import fit_clean as FC
from fit_clean import MIN_CARDS, MIN_DELAYS
from fit_models import split_of
import inference
from inference import pieces
from runlog import log_run

SEED = 20261008
FC.TH = np.exp(np.linspace(np.log(1e-7), np.log(20.0), 140))     # widened grid (pieces() reads FC.TH live)
STARTS = {"single": [[]], "gamma": [[np.log(0.5)], [np.log(2.0)]], "lognorm": [[np.log(1.0)], [np.log(2.0)]]}

def prep(df):
    df = df.copy(); df["cell"] = df.user + "|" + df.learn_seq + "|" + df.n_learn_days.astype(str)
    g = df.groupby("cell").agg(n=("recalled", "size"), nd=("elapsed_days", "nunique"))
    df = df[df.cell.isin(g[(g.n >= MIN_CARDS) & (g.nd >= MIN_DELAYS)].index)]
    sched = df.groupby("cell").elapsed_days.agg(lambda x: x.mode().iat[0]).rename("sched")
    a = df.groupby(["cell", "elapsed_days"]).recalled.agg(["size", "sum"]).reset_index().join(sched, on="cell")
    return a.assign(overdue=lambda d: d.elapsed_days - d.sched)

def run(a, label):
    codes, uniq = pd.factorize(a.cell); nc = len(uniq)
    t, n, s = a.elapsed_days.values.astype(float), a["size"].values.astype(float), a["sum"].values.astype(float)
    print(f"\n===== {label}:  cells {nc}  cards {int(n.sum())}  rows {len(a)} =====")
    ll, fitted = {}, {}
    for m, starts in STARTS.items():
        best = None
        for st in starts:
            r = minimize(FC.nll, np.r_[st, logit(0.95), logit(0.15)], args=(m, codes, t, n, s, nc),
                         method="Nelder-Mead", options=dict(xatol=1e-4, fatol=1e-6, maxiter=2000, maxfev=2000))
            if best is None or r.fun < best.fun: best = r
        fitted[m] = best.x
        rowll, theta, _ = pieces(best.x, m, codes, t, n, s, nc)
        ll[m] = np.bincount(codes, weights=rowll, minlength=nc)
        assert abs(ll[m].sum() + best.fun) < 1.0, f"per-cell loglik {ll[m].sum():.1f} != fit {-best.fun:.1f}"  # guards the bug above
        atlo = (theta <= FC.TH[0] * 1.001).mean(); athi = (theta >= FC.TH[-1] * 0.999).mean()
        i = 1 if m != "single" else 0
        sh = "" if m == "single" else (f"k={np.exp(best.x[0]):.3f} " if m == "gamma" else f"sigma={np.exp(best.x[0]):.3f} ")
        print(f"  {m:8s} -logL {best.fun:10.1f}  {sh}A={expit(best.x[i]):.3f} B={expit(best.x[i+1]):.3f}"
              f"  theta median {np.median(theta):.4f}  at grid floor {atlo:.1%}  at ceiling {athi:.1%}")
    rowll, theta, p = pieces(fitted["lognorm"], "lognorm", codes, t, n, s, nc)
    a = a.assign(obs=s/n, p=p, w=n)
    b = pd.cut(a.overdue, [-100000,-1,0,1,3,7,14,30,100000], labels=["early","on time","1","2-3","4-7","8-14","15-30","31+"])
    r = a.groupby(b, observed=True).apply(lambda x: pd.Series({"observed": np.average(x.obs, weights=x.w),
        "predicted": np.average(x.p, weights=x.w), "cards": int(x.w.sum())}), include_groups=False)
    r["obs - pred"] = r.observed - r.predicted
    print("  observed vs predicted recall by overdueness (lognorm):"); print(r.round(4).to_string())
    rng = np.random.default_rng(SEED)
    for lab, m1, m2 in [("heterogeneity (best of g/ln) - single", None, "single"), ("lognorm - gamma", "lognorm", "gamma")]:
        a1 = ll["lognorm"] if m1 is None and ll["lognorm"].sum() > ll["gamma"].sum() else (ll["gamma"] if m1 is None else ll[m1])
        d = a1 - ll[m2]
        draws = np.array([d[rng.integers(0, nc, nc)].sum() for _ in range(2000)])
        lo, hi = np.percentile(draws, [2.5, 97.5])
        print(f"  {lab:38s} {d.sum():+8.1f}  95% CI [{lo:+8.1f},{hi:+8.1f}]  P(>0)={np.mean(draws>0):.3f}  cells favouring {np.mean(d>0):.1%}")

def main(path, split="dev"):
    df = pd.read_csv(path, dtype={"learn_seq": str}).fillna({"learn_seq": ""})
    df = df[(df.elapsed_days >= 1) & (df.user.map(split_of) == split)]
    print(f"SPLIT = {split}   users {df.user.nunique()}   cards {len(df)}")
    a = prep(df)
    run(a, "ALL overdueness")
    run(a[a.overdue <= 30], "overdue <= 30 d (drops the badly-fitted tail)")
    log_run(script=__file__, seed=SEED, data=path, note=f"robustness: widened theta grid, P(>0), tail-trimmed refit [{split} users]")

if __name__ == "__main__":
    if len(sys.argv) < 2: sys.exit(__doc__)
    main(sys.argv[1], "confirm" if "--confirm" in sys.argv else "dev")
