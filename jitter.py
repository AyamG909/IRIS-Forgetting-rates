"""
THE FLAW, AND WHAT IT WOULD COST TO FIX IT.

The flaw, stated mechanically: a spaced-repetition app sets the next interval as a
deterministic function of the card's own history, t = g(h). Inside any stratum fine enough
to block the confounding, every card then gets the SAME interval, so Var(t | h) = 0 and the
forgetting curve is not identified. The app cannot learn the memory model it relies on from
its own logs, however many rows it collects.

The fix follows from the diagnosis: make the interval non-deterministic. Multiply each
scheduled interval by a small random factor, exp(N(0, j)). That restores the delay variation
the estimator needs. It costs retention, because some cards are now reviewed later than
intended.

This measures both sides of that trade in a world where the truth is KNOWN (K_TRUE from
sim_end2end.py). For a range of jitter levels it reports:
    k_naive    the shape a CONVENTIONAL pooled fit recovers from the app's own logs
    retention  the recall rate the learner actually experiences
A jitter level is worth paying for if k_naive approaches K_TRUE while retention barely moves.

Usage: python3 jitter.py [out.csv]
"""
import sys, os, time
import numpy as np, pandas as pd
from scipy import stats
from scipy.optimize import minimize
from scipy.special import expit, logit

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from runlog import log_run

SEED = 20261008
N_USERS, CARDS_PER = 100, 4700
K_TRUE, A_TRUE, B_TRUE = 0.30, 0.99, 0.10
FAIL_A, FAIL_B = -1.5, 0.9
EASY_A, EASY_B = -0.8, -0.8
P_ONTIME, P_EARLY = 0.47, 0.12
OD_MAX = 300.0
JITTERS = [0.0, 0.10, 0.25, 0.50, 0.80]

# ---- the conventional pooled fit, as in fit_models.py ----
U = np.linspace(-14, 6, 2400); LAM = np.exp(U)

def Rpool(th, d):
    k, b = np.exp(th[:2])
    lp = stats.gamma.logpdf(LAM, a=k, scale=1/b) + U
    w = np.exp(lp - lp.max()); w /= w.sum()
    return np.exp(-np.outer(d, LAM)) @ w

def nll_pool(th, d, n, s):
    R = Rpool(th, d); A, B = expit(th[2]), expit(th[3])
    p = np.clip(A*R + B*(1-R), 1e-9, 1-1e-9)
    return -(s*np.log(p) + (n-s)*np.log1p(-p)).sum()

def simulate(j, seed):
    """the same world as sim_end2end.py, with the scheduled interval jittered by exp(N(0,j))"""
    rng = np.random.default_rng(seed)
    out = []
    for u in range(N_USERS):
        n = CARDS_PER
        theta = np.exp(rng.normal(np.log(0.04), 0.6))
        gg, ge = int(rng.choice([1, 2])), int(rng.choice([4, 5]))
        nu = rng.gamma(K_TRUE, 1.0/K_TRUE, n); lam = theta*nu
        ln = np.log(np.maximum(nu, 1e-12))
        f1 = rng.random(n) < expit(FAIL_A + FAIL_B*ln)
        f2 = f1 & (rng.random(n) < expit(FAIL_A + FAIL_B*ln))
        easy = (~f1) & (rng.random(n) < expit(EASY_A + EASY_B*ln))
        sched = np.where(easy, ge, gg).astype(float)
        if j > 0:                                   # <-- the only change the app would make
            sched = np.maximum(np.round(sched * np.exp(rng.normal(0, j, n))), 1)
        r = rng.random(n)
        od = np.where(r < P_ONTIME, 0,
             np.where(r < P_ONTIME + P_EARLY, -rng.integers(1, 3, n),
                      np.round(np.exp(rng.uniform(np.log(1.0), np.log(OD_MAX), n)))))
        t = np.maximum(sched + od, 1).astype(int)
        R = np.exp(-lam*t)
        rec = (rng.random(n) < A_TRUE*R + B_TRUE*(1-R)).astype(int)
        out.append(pd.DataFrame({"t": t, "rec": rec, "sched": sched.astype(int)}))
    return pd.concat(out, ignore_index=True)

def main(out="jitter_results.csv"):
    print(f"TRUE k = {K_TRUE}.  What a CONVENTIONAL pooled fit recovers, by interval jitter.\n")
    print(f"{'jitter':>8} {'distinct':>9} {'k_naive':>10} {'A':>7} {'B':>7} "
          f"{'retention':>10} {'cost pp':>8}")
    rows, base = [], None
    for j in JITTERS:
        t0 = time.time()
        d = simulate(j, SEED + int(j*1000))
        d = d[d.t >= 1]
        agg = d.groupby("t").rec.agg(["size", "sum"]).reset_index()
        dd = agg.t.values.astype(float); n = agg["size"].values.astype(float)
        s = agg["sum"].values.astype(float)
        best = None
        for x0 in ([np.log(0.5), np.log(15)], [np.log(1.5), np.log(50)], [np.log(0.3), np.log(8)]):
            r = minimize(nll_pool, np.r_[x0, logit(0.95), logit(0.2)], args=(dd, n, s),
                         method="Nelder-Mead",
                         options=dict(xatol=1e-4, fatol=1e-6, maxiter=1500, maxfev=1500))
            if best is None or r.fun < best.fun: best = r
        k = float(np.exp(best.x[0])); ret = float(d.rec.mean())
        if base is None: base = ret
        rows.append(dict(jitter=j, distinct_sched=int(d.sched.nunique()), k_naive=k,
                         A=float(expit(best.x[2])), B=float(expit(best.x[3])),
                         retention=ret, cost_pp=100*(base-ret), secs=round(time.time()-t0, 1)))
        print(f"{j:>8.2f} {rows[-1]['distinct_sched']:>9} {k:>10.3f} {rows[-1]['A']:>7.3f} "
              f"{rows[-1]['B']:>7.3f} {ret:>10.3f} {rows[-1]['cost_pp']:>+8.2f}", flush=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\nwrote {out}")
    print("Read: k_naive near 16 means the pooled fit sees NO heterogeneity; near "
          f"{K_TRUE} means it has recovered the truth. 'cost pp' is retention given up "
          "against no jitter.")
    log_run(script=__file__, seed=SEED, data="simulated",
            note=f"jitter trade-off: naive-fit recovery of k_true={K_TRUE} vs retention cost, "
                 f"jitters {JITTERS}", outputs=[out])

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "jitter_results.csv")
