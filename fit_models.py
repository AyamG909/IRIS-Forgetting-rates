"""
Fit & compare heterogeneity models on first_reviews.csv (output of extract_first_reviews.py).
Recall prob at delay t:   p(t) = A*R(t) + B*(1-R(t))      A = P(recall | no forgetting) (slips), B = long-delay floor (guessing/relearned)
R(t) = E[exp(-lambda t)] with lambda ~  single rate | Gamma(k, beta) | lognormal(mu, sigma)  (R computed numerically on a log-lambda grid)
Plus a SATURATED comparator: one free recall probability per delay (upper bound on achievable fit => measures misspecification).
Design: users are split into DEV and CONFIRM by a fixed hash of the user id. Fit on DEV only. Evaluate on CONFIRM only (log-loss per card),
with a bootstrap over USERS for the Gamma-vs-lognormal difference.   Run on DEV first; touch CONFIRM once, at the end.
Usage:  python3 fit_models.py first_reviews.csv [--confirm]      (without --confirm only DEV is fitted and reported in-sample)
"""
import sys, hashlib, numpy as np, pandas as pd
from scipy import stats
from scipy.optimize import minimize
from scipy.special import expit, logit
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from runlog import log_run

SEED = 20261008
U = np.linspace(-14, 6, 2400); LAM = np.exp(U)

def split_of(user):  # fixed rule: decided before looking at any outcomes
    return "dev" if int(hashlib.md5(str(user).encode()).hexdigest(), 16) % 2 == 0 else "confirm"

def weights(model, th):
    if model == "gamma":
        k, b = np.exp(th[:2]); lp = stats.gamma.logpdf(LAM, a=k, scale=1/b) + U
    else:
        m, s = th[0], np.exp(th[1]); lp = stats.norm.logpdf(U, m, s)
    w = np.exp(lp - lp.max()); return w / w.sum()

def Rcurve(model, th, d):
    if model == "single": return np.exp(-np.exp(th[0]) * d)
    return np.exp(-np.outer(d, LAM)) @ weights(model, th)

NRATE = {"single": 1, "gamma": 2, "lognorm": 2}
def prob(model, th, d):
    R = Rcurve(model, th[:NRATE[model]], d); A, B = expit(th[NRATE[model]]), expit(th[NRATE[model] + 1])
    return np.clip(A * R + B * (1 - R), 1e-9, 1 - 1e-9)

def nll(th, model, d, n, s):
    p = prob(model, th, d); return -(s * np.log(p) + (n - s) * np.log1p(-p)).sum()

STARTS = {"single": [[np.log(0.03)]],
          "gamma": [np.log([0.5, 15]), np.log([1.5, 50]), np.log([0.3, 8])],
          "lognorm": [[np.log(0.02), 0.5], [np.log(0.02), 1.5], [np.log(0.005), 1.0]]}

def fit(model, d, n, s):
    best = None
    for x0 in STARTS[model]:
        x = np.r_[x0, logit(0.95), logit(0.2)]
        r = minimize(nll, x, args=(model, d, n, s), method="Nelder-Mead", options=dict(xatol=1e-4, fatol=1e-7, maxiter=3000, maxfev=3000))
        r = minimize(nll, r.x, args=(model, d, n, s), method="Nelder-Mead", options=dict(xatol=1e-5, fatol=1e-8, maxiter=3000, maxfev=3000))
        if best is None or r.fun < best.fun: best = r
    return best

def per_user(df, delays):
    g = df.groupby(["user", "delay"]).agg(n=("recalled", "size"), s=("recalled", "sum")).reset_index()
    return g

def main(path, do_confirm=False):
    df = pd.read_csv(path)
    df = df[(df["elapsed_days"] >= 1)].copy(); df["delay"] = df["elapsed_days"].astype(int)
    df["split"] = df["user"].map(split_of)
    dev = df[df.split == "dev"]; conf = df[df.split == "confirm"]
    print(f"cards: total {len(df)}  dev {len(dev)} ({dev.user.nunique()} users)  confirm {len(conf)} ({conf.user.nunique()} users)")
    print("delay values (dev):", sorted(dev.delay.unique())[:20], "...", f"({dev.delay.nunique()} distinct)")
    agg = dev.groupby("delay").agg(n=("recalled", "size"), s=("recalled", "sum")).reset_index()
    d, n, s = agg.delay.values.astype(float), agg.n.values.astype(float), agg.s.values.astype(float)
    sat_ll = -(s * np.log(np.clip(s / n, 1e-9, 1)) + (n - s) * np.log(np.clip(1 - s / n, 1e-9, 1))).sum()
    fits = {m: fit(m, d, n, s) for m in NRATE}
    npar = {m: NRATE[m] + 2 for m in NRATE}
    print("\nDEV (in-sample)  model     -logL     AIC    params")
    for m, f in fits.items():
        th = f.x; r = th[:NRATE[m]]
        if m == "single": desc = f"lambda={np.exp(r[0]):.4f}/d"
        elif m == "gamma": desc = f"k={np.exp(r[0]):.3f} beta={np.exp(r[1]):.2f}"
        else: desc = f"mu={r[0]:.2f} sigma={np.exp(r[1]):.2f}"
        print(f"                 {m:8s} {f.fun:9.1f} {2*f.fun+2*npar[m]:9.1f}   {desc}  A={expit(th[NRATE[m]]):.3f} B={expit(th[NRATE[m]+1]):.3f}")
    print(f"                 saturated {sat_ll:8.1f}   (one free probability per delay; gap to the best model = misspecification)")
    if do_confirm:
        pu = per_user(conf, None); rng = np.random.default_rng(SEED)
        for m in fits: pu[m] = -(pu.s * np.log(prob(m, fits[m].x, pu.delay.values.astype(float))) + (pu.n - pu.s) * np.log1p(-prob(m, fits[m].x, pu.delay.values.astype(float))))
        N = pu.n.sum(); print(f"\nCONFIRM (held-out, {N} cards) mean log-loss per card:")
        for m in fits: print(f"   {m:8s} {pu[m].sum()/N:.5f}")
        users = pu.user.unique(); byu = pu.groupby("user")[["n", "gamma", "lognorm"]].sum()
        diffs = []
        for _ in range(2000):
            b = byu.loc[rng.choice(users, len(users))]; diffs.append((b.gamma.sum() - b.lognorm.sum()) / b.n.sum())
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        print(f"   Gamma minus lognormal log-loss per card: {(byu.gamma.sum()-byu.lognorm.sum())/N:+.6f}  95% CI over users [{lo:+.6f}, {hi:+.6f}]  (negative = Gamma better)")
    log_run(script=__file__, seed=SEED, data=path, note="model comparison" + (" + CONFIRM" if do_confirm else " (dev only)"))

if __name__ == "__main__":
    if len(sys.argv) < 2: sys.exit(__doc__)
    main(sys.argv[1], "--confirm" in sys.argv)
