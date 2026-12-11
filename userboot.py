"""
USER-LEVEL BOOTSTRAP for the heterogeneity gain and the Gamma-vs-lognormal contrast.   (POST-HOC, 30 Oct 2026)

Why this exists. robust.py and inference.py resample CELLS, holding the fitted parameters fixed. Cells that
belong to one user share that user's lateness habits and grading habits, so they are not independent, and
a cell-level interval is probably too narrow. This resamples USERS instead.

What it does NOT do: it still holds the fitted parameters fixed (refitting inside every resample is the next
step up and far more expensive). So it widens the interval for dependence between cells; it does not add
parameter uncertainty.

It first REPRODUCES robust.py's cell-level numbers (same fits, same seed) as a check that the fits match,
then reports the user-level interval beside them. It also asks whether the 31+ day misfit (observed recall
above predicted) comes from many users or from a few.

Usage: python3 userboot.py v3.csv dev        development users
       python3 userboot.py v3.csv confirm    the 51 held-out users. POST-HOC: the pre-registered run is already
                                             scored; this is a different, later analysis and must be labelled so.
"""
import sys, os, numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.special import logit

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import robust as R
import fit_clean as FC
from fit_models import split_of
from inference import pieces
from runlog import log_run

NB = 2000


def fit_all(a):
    codes, uniq = pd.factorize(a.cell); nc = len(uniq)
    t = a.elapsed_days.values.astype(float)
    n = a["size"].values.astype(float); s = a["sum"].values.astype(float)
    ll, fitted, rowp = {}, {}, {}
    for m, starts in R.STARTS.items():
        best = None
        for st in starts:
            r = minimize(FC.nll, np.r_[st, logit(0.95), logit(0.15)], args=(m, codes, t, n, s, nc),
                         method="Nelder-Mead", options=dict(xatol=1e-4, fatol=1e-6, maxiter=2000, maxfev=2000))
            if best is None or r.fun < best.fun:
                best = r
        fitted[m] = best.x
        rowll, theta, p = pieces(best.x, m, codes, t, n, s, nc)
        ll[m] = np.bincount(codes, weights=rowll, minlength=nc)
        rowp[m] = p
    return ll, uniq, fitted, rowp, codes, n, s


def interval(d_cell, groups, ng, rng):
    """total difference and bootstrap CI when resampling `groups` (cells or users)."""
    gsum = np.bincount(groups, weights=d_cell, minlength=ng)
    draws = np.array([gsum[rng.integers(0, ng, ng)].sum() for _ in range(NB)])
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return d_cell.sum(), lo, hi, float(np.mean(draws > 0))


def report(a, label):
    ll, uniq, fitted, rowp, codes, n, s = fit_all(a)
    nc = len(uniq)
    users = np.array([c.split("|")[0] for c in uniq])
    ucode, uuniq = pd.factorize(users); nu = len(uuniq)
    print(f"\n===== {label}: cells {nc}  users {nu}  cards {int(n.sum())} =====")
    best_het = "lognorm" if ll["lognorm"].sum() > ll["gamma"].sum() else "gamma"
    contrasts = [(f"heterogeneity ({best_het}) - single", ll[best_het] - ll["single"]),
                 ("lognorm - gamma", ll["lognorm"] - ll["gamma"])]
    for name, d in contrasts:
        # cell-level, same seed/order as robust.py -> should reproduce its numbers
        rng = np.random.default_rng(R.SEED)
        c_tot, c_lo, c_hi, c_p = interval(d, np.arange(nc), nc, rng)
        rng = np.random.default_rng(R.SEED)
        u_tot, u_lo, u_hi, u_p = interval(d, ucode, nu, rng)
        print(f"  {name:36s} {c_tot:+9.1f}")
        print(f"      cell-level bootstrap   95% CI [{c_lo:+9.1f},{c_hi:+9.1f}]  P(>0)={c_p:.3f}")
        print(f"      USER-level bootstrap   95% CI [{u_lo:+9.1f},{u_hi:+9.1f}]  P(>0)={u_p:.3f}   "
              f"width ratio user/cell = {(u_hi-u_lo)/(c_hi-c_lo):.2f}")
    per_user = pd.Series(contrasts[0][1]).groupby(ucode).sum()
    print(f"  users whose cells favour heterogeneity (net gain > 0): {(per_user > 0).mean():.1%} of {nu}; "
          f"largest single user = {per_user.max() / per_user.sum():.1%} of the total gain")

    # where does the long-overdue misfit (observed above predicted) come from?
    p = rowp["lognorm"]
    od = a.overdue.values
    ucode_row = ucode[codes]
    tail = od > 30
    if tail.sum():
        resid = pd.Series(s[tail] - n[tail] * p[tail]).groupby(ucode_row[tail]).sum()
        cnt = pd.Series(n[tail]).groupby(ucode_row[tail]).sum()
        pos = (resid > 0).mean()
        top5 = resid.sort_values(ascending=False).head(5).sum() / resid.sum() if resid.sum() > 0 else float("nan")
        print(f"  31+ day misfit: {len(resid)} users contribute cards; net under-prediction in {pos:.1%} of them; "
              f"top 5 users hold {top5:.1%} of the total excess recall")
    return fitted


def main(path, split):
    df = pd.read_csv(path, dtype={"learn_seq": str}).fillna({"learn_seq": ""})
    df = df[(df.elapsed_days >= 1) & (df.user.map(split_of) == split)]
    print(f"SPLIT = {split}   users {df.user.nunique()}   cards {len(df)}   [POST-HOC user-level bootstrap]")
    a = R.prep(df)
    report(a, "ALL overdueness")
    report(a[a.overdue <= 30], "overdue <= 30 d")
    log_run(script=__file__, seed=R.SEED, data=path,
            note=f"POST-HOC user-level bootstrap of heterogeneity gain, {split} users; params held fixed")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
