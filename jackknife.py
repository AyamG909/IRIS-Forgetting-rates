"""
IS THE HETEROGENEITY GAIN DRIVEN BY ONE USER?   (POST-HOC, 31 Oct 2026)

userboot.py reported that the largest single user holds 27.7% (dev) of the total gain, but never removed
anyone. This does. Two things:

  (A) CHEAP LEAVE-ONE-OUT, parameters held at the full-sample fit. gain_without_u = total - that user's cells'
      contribution. Instant, and it shows the whole distribution, but it does not refit, so it answers
      "how much of the measured gain does each user supply", not "what would the study have concluded".

  (B) REFIT WITHOUT THEM. Drop the single largest contributor and refit from scratch; then drop the top five
      and refit again. This is the honest answer to "is this one person?" Cell-level and user-level bootstrap
      intervals are reported for each, as in userboot.py.

POST-HOC robustness, like userboot.py. No pre-registered prediction. Development users only; the 51 held-out
users are not touched. Dropping a user cannot change another user's cells (a cell belongs to one user), so
filtering the prepared table is identical to re-running prep without them.

Usage: python3 jackknife.py v3.csv [dev|confirm]     default dev
"""
import sys, os
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import robust as R
from fit_models import split_of
from userboot import fit_all, interval
from runlog import log_run


def gain_of(a):
    """refit and return (per-cell heterogeneity gain, cell ids, which family won)."""
    ll, uniq, fitted, rowp, codes, n, s = fit_all(a)
    best = "lognorm" if ll["lognorm"].sum() > ll["gamma"].sum() else "gamma"
    return ll[best] - ll["single"], uniq, best, fitted


def report(a, label):
    d, uniq, best, fitted = gain_of(a)
    nc = len(uniq)
    users = np.array([c.split("|")[0] for c in uniq])
    ucode, uuniq = pd.factorize(users); nu = len(uuniq)
    rng = np.random.default_rng(R.SEED)
    c_tot, c_lo, c_hi, c_p = interval(d, np.arange(nc), nc, rng)
    rng = np.random.default_rng(R.SEED)
    _, u_lo, u_hi, u_p = interval(d, ucode, nu, rng)
    k = fitted["gamma"][0]
    print(f"  {label:34s} users {nu:3d} cells {nc:4d}  gain {c_tot:+8.1f}  "
          f"cell CI [{c_lo:+8.1f},{c_hi:+8.1f}]  user CI [{u_lo:+8.1f},{u_hi:+8.1f}]  "
          f"P(>0) cell {c_p:.3f} user {u_p:.3f}  winner {best}")
    return d, uniq, users


def main(path, split):
    df = pd.read_csv(path, dtype={"learn_seq": str}).fillna({"learn_seq": ""})
    df = df[(df.elapsed_days >= 1) & (df.user.map(split_of) == split)]
    a = R.prep(df)
    a = a[a.overdue.notna()]
    print(f"SPLIT = {split}   users {df.user.nunique()}   cards {len(df)}   [POST-HOC, all overdueness]\n")

    print("FULL SAMPLE")
    d, uniq, users = report(a, "all users")

    per_user = pd.Series(d).groupby(users).sum().sort_values(ascending=False)
    total = per_user.sum()
    print("\n(A) CHEAP LEAVE-ONE-OUT (parameters held at the full-sample fit, no refit)")
    print(f"    users {len(per_user)};  share of total gain held by the largest {per_user.iloc[0]/total:.1%}, "
          f"top 5 {per_user.head(5).sum()/total:.1%}")
    loo = total - per_user
    print(f"    gain after removing each single user: min {loo.min():+.1f}  median {loo.median():+.1f}  "
          f"max {loo.max():+.1f}   (full {total:+.1f})")
    print(f"    users whose removal would drive the gain below zero: {(loo <= 0).sum()}")
    print("    largest five contributors (user, gain, share):")
    for u, v in per_user.head(5).items():
        print(f"      {u:38s} {v:+9.1f}  {v/total:6.1%}")

    print("\n(B) REFIT WITHOUT THEM")
    drop1 = set(per_user.head(1).index)
    drop5 = set(per_user.head(5).index)
    ucol = a.cell.str.split("|").str[0]
    report(a[~ucol.isin(drop1)], "minus top 1 contributor")
    report(a[~ucol.isin(drop5)], "minus top 5 contributors")

    log_run(script=__file__, seed=R.SEED, data=path,
            note=f"POST-HOC jackknife: leave-one-out and refits without the largest contributors, {split} users")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else sys.exit(__doc__),
         sys.argv[2] if len(sys.argv) > 2 else "dev")
