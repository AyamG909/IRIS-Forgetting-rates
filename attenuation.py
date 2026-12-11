"""
ATTENUATION OF THE SHAPE PARAMETER vs CARDS PER CELL.

RECONSTRUCTION, written 29 Oct 2026. The original attenuation.py was lost (it ran in an
environment that was not preserved); this script rebuilds the study from sim_end2end.py's
generator and fit_clean.py's estimator, using the same constants. Numbers it produces are
from THIS script and may differ from the earlier run. Report these, not the earlier ones.

Question: is the ~2x understatement of the shape parameter k an artefact of thin cells?
Method: regenerate the synthetic world at several cards-per-user settings (which drives
cards per cell), holding K_TRUE fixed, refit the within-cell Gamma model, record recovered k.
If the bias is a thin-cell artefact, it should shrink as cells get fatter.

Usage: python3 attenuation.py [out.csv]
"""
import sys, os, time
import numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fit_clean import Rgrid, nll, MIN_CARDS, MIN_DELAYS
from runlog import log_run

# ---- constants copied verbatim from sim_end2end.py ----
SEED      = 20261008
N_USERS   = 100
K_TRUE    = 0.30
A_TRUE    = 0.99
B_TRUE    = 0.10
FAIL_A, FAIL_B = -1.5, 0.9
EASY_A, EASY_B = -0.8, -0.8
P_ONTIME, P_EARLY = 0.47, 0.12
OD_MAX = 300.0

SWEEP = [400, 1200, 2400, 4700]


def simulate(cards_per, seed):
    """Identical generator to sim_end2end.py, parameterised by cards per user."""
    rng = np.random.default_rng(seed)
    recs = []
    for u in range(N_USERS):
        n = cards_per
        theta = np.exp(rng.normal(np.log(0.04), 0.6))
        grad_good = int(rng.choice([1, 2]))
        grad_easy = int(rng.choice([4, 5]))
        nu = rng.gamma(K_TRUE, 1.0 / K_TRUE, n)
        lam = theta * nu
        ln = np.log(np.maximum(nu, 1e-12))
        f1 = rng.random(n) < expit(FAIL_A + FAIL_B * ln)
        f2 = f1 & (rng.random(n) < expit(FAIL_A + FAIL_B * ln))
        easy = (~f1) & (rng.random(n) < expit(EASY_A + EASY_B * ln))
        seq = np.where(f2, "1,1,3", np.where(f1, "1,3", np.where(easy, "4", "3")))
        sched = np.where(easy, grad_easy, grad_good)
        r = rng.random(n)
        od = np.where(r < P_ONTIME, 0,
             np.where(r < P_ONTIME + P_EARLY, -rng.integers(1, 3, n),
                      np.round(np.exp(rng.uniform(np.log(1.0), np.log(OD_MAX), n)))))
        t = np.maximum(sched + od, 1).astype(int)
        R = np.exp(-lam * t)
        rec = (rng.random(n) < A_TRUE * R + B_TRUE * (1 - R)).astype(int)
        recs.append(pd.DataFrame({"user": f"sim-{u}", "learn_seq": seq,
                                  "n_learn_days": 1, "elapsed_days": t, "recalled": rec}))
    return pd.concat(recs, ignore_index=True)


def fit_gamma(df):
    """The within-cell Gamma fit from fit_clean.py, returning recovered k, A, B."""
    df = df[df.elapsed_days >= 1].copy()
    df["cell"] = df.user + "|" + df.learn_seq + "|" + df.n_learn_days.astype(str)
    g = df.groupby("cell").agg(n=("recalled", "size"), nd=("elapsed_days", "nunique"))
    keep = g[(g.n >= MIN_CARDS) & (g.nd >= MIN_DELAYS)].index
    df = df[df.cell.isin(keep)]
    a = df.groupby(["cell", "elapsed_days"]).recalled.agg(["size", "sum"]).reset_index()
    codes, uniq = pd.factorize(a.cell)
    t = a.elapsed_days.values.astype(float)
    n = a["size"].values.astype(float)
    s = a["sum"].values.astype(float)

    best = None
    for st in ([np.log(0.5)], [np.log(2.0)], [np.log(8.0)]):
        x0 = np.r_[st, logit(0.95), logit(0.15)]
        r = minimize(nll, x0, args=("gamma", codes, t, n, s, len(uniq)),
                     method="Nelder-Mead",
                     options=dict(xatol=1e-4, fatol=1e-6, maxiter=2000, maxfev=2000))
        if best is None or r.fun < best.fun:
            best = r
    return dict(cells=len(uniq), cards=int(n.sum()),
                cards_per_cell=int(n.sum() / len(uniq)),
                k_fit=float(np.exp(best.x[0])),
                A=float(expit(best.x[1])), B=float(expit(best.x[2])),
                nll=float(best.fun))


def main(out="attenuation_results.csv"):
    print(f"TRUE k = {K_TRUE}.  Sweeping cards per user: {SWEEP}", flush=True)
    print(f"{'cards/user':>11} {'cells':>7} {'cards':>9} {'cards/cell':>11} "
          f"{'k_fit':>8} {'ratio':>7} {'A':>6} {'B':>6}", flush=True)
    rows = []
    for cp in SWEEP:
        t0 = time.time()
        df = simulate(cp, SEED + cp)
        res = fit_gamma(df)
        res["cards_per_user"] = cp
        res["k_true"] = K_TRUE
        res["ratio"] = res["k_fit"] / K_TRUE
        res["secs"] = round(time.time() - t0, 1)
        rows.append(res)
        print(f"{cp:>11} {res['cells']:>7} {res['cards']:>9} {res['cards_per_cell']:>11} "
              f"{res['k_fit']:>8.3f} {res['ratio']:>6.2f}x {res['A']:>6.3f} {res['B']:>6.3f}",
              flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(out, index=False)
    print(f"\nwrote {out}", flush=True)
    print("\nReading: if the ratio stays near constant as cards/cell grows, the understatement "
          "is not a thin-cell artefact.", flush=True)
    log_run(script=__file__, seed=SEED, data="simulated",
            note=f"attenuation sweep (RECONSTRUCTION), k_true={K_TRUE}, cards/user {SWEEP}",
            outputs=[out])


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "attenuation_results.csv")
