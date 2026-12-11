"""
PARAMETRIC BOOTSTRAP UNDER THE NO-HETEROGENEITY NULL.

The question: the within-cell model carries one free rate per cell, so how large a
"heterogeneity gain" would appear even if every card forgot at the same rate?

placebo.py answered a different and weaker question by permuting delays inside cells.
That breaks the delay-recall relationship altogether, leaving both models misspecified,
and it inflates the gain because the shape parameter then has to carry the differences in
LEVEL between cells. The correct null keeps the model structure and removes only the thing
being tested.

Method:
  1. Fit the SINGLE-rate model to the real DEV data. Keep A, B and the profiled theta_c.
  2. Simulate new recall counts for every (cell, delay) row from that fitted model,
     with the real row sizes. By construction there is NO heterogeneity.
  3. Fit single and Gamma to the simulated data and record the gain.
  4. Repeat. The real gain is read against this distribution.

Usage: python3 nulltest.py v3.csv [n_replicates] [--append]
"""
import sys, os, json
import numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fit_clean as FC
from fit_clean import MIN_CARDS, MIN_DELAYS
from fit_models import split_of
from runlog import log_run

FC.TH = np.exp(np.linspace(np.log(1e-7), np.log(20.0), 140))
SEED = 20261008
OUT = "nulltest_results.json"


def prep(path):
    df = pd.read_csv(path, dtype={"learn_seq": str}).fillna({"learn_seq": ""})
    df = df[(df.elapsed_days >= 1) & (df.user.map(split_of) == "dev")].copy()
    df["cell"] = df.user + "|" + df.learn_seq + "|" + df.n_learn_days.astype(str)
    g = df.groupby("cell").agg(n=("recalled", "size"), nd=("elapsed_days", "nunique"))
    df = df[df.cell.isin(g[(g.n >= MIN_CARDS) & (g.nd >= MIN_DELAYS)].index)]
    a = df.groupby(["cell", "elapsed_days"]).recalled.agg(["size", "sum"]).reset_index()
    codes, uniq = pd.factorize(a.cell)
    return (codes, a.elapsed_days.values.astype(float),
            a["size"].values.astype(float), a["sum"].values.astype(float), len(uniq))


def fit(model, codes, t, n, s, nc, x0):
    return minimize(FC.nll, np.array(x0, float), args=(model, codes, t, n, s, nc),
                    method="Nelder-Mead",
                    options=dict(xatol=1e-4, fatol=1e-6, maxiter=900, maxfev=900))


def theta_hat(x, codes, t, n, s, nc):
    """the profiled theta_c actually chosen for each cell under the single-rate fit"""
    A, B = expit(x[0]), expit(x[1])
    Rg = FC.Rgrid("single", None)
    xg = np.outer(FC.TH, t)
    R = np.interp(np.log(np.maximum(xg, 1e-12)), FC.LX, Rg, left=1.0, right=0.0)
    p = np.clip(A * R + B * (1 - R), 1e-9, 1 - 1e-9)
    ll = s * np.log(p) + (n - s) * np.log1p(-p)
    tot = np.vstack([np.bincount(codes, weights=ll[j], minlength=nc) for j in range(len(FC.TH))])
    return FC.TH[tot.argmax(axis=0)], A, B


def main(path, nrep=2, append=False):
    codes, t, n, s, nc = prep(path)
    print(f"{path}  DEV  cells {nc}  cards {int(n.sum()):,}")

    r_single = fit("single", codes, t, n, s, nc, [logit(0.95), logit(0.15)])
    r_gamma = fit("gamma", codes, t, n, s, nc, [np.log(0.5), logit(0.95), logit(0.15)])
    real_gain = r_single.fun - r_gamma.fun
    print(f"REAL   gain {real_gain:+.1f}   k {np.exp(r_gamma.x[0]):.3f}")

    th, A, B = theta_hat(r_single.x, codes, t, n, s, nc)
    Rg = FC.Rgrid("single", None)
    R = np.interp(np.log(np.maximum(th[codes] * t, 1e-12)), FC.LX, Rg, left=1.0, right=0.0)
    p_null = np.clip(A * R + B * (1 - R), 1e-9, 1 - 1e-9)   # no heterogeneity anywhere

    rows = json.load(open(OUT)) if (append and os.path.exists(OUT)) else []
    rng = np.random.default_rng(SEED + 1000 * len(rows))
    for i in range(nrep):
        s_sim = rng.binomial(n.astype(int), p_null).astype(float)
        a = fit("single", codes, t, n, s_sim, nc, [logit(0.95), logit(0.15)])
        b = fit("gamma", codes, t, n, s_sim, nc, [np.log(0.5), logit(0.95), logit(0.15)])
        g = a.fun - b.fun
        rows.append(dict(rep=len(rows) + 1, gain=float(g), k=float(np.exp(b.x[0])),
                         real_gain=float(real_gain)))
        print(f"  null rep {len(rows):>2}  gain {g:>+9.1f}   k {np.exp(b.x[0]):>7.3f}", flush=True)

    json.dump(rows, open(OUT, "w"), indent=1)
    gains = [r["gain"] for r in rows]
    print(f"\n  real {real_gain:+.1f}   null gains n={len(gains)}  "
          f"mean {np.mean(gains):+.1f}  max {np.max(gains):+.1f}")
    print(f"  null replicates at or above the real gain: {sum(g >= real_gain for g in gains)}/{len(gains)}")
    log_run(script=__file__, seed=SEED, data=path,
            note=f"parametric bootstrap under the single-rate null; real gain {real_gain:.1f}; "
                 f"{len(gains)} null reps, mean {np.mean(gains):.1f}, max {np.max(gains):.1f}",
            outputs=[OUT])


if __name__ == "__main__":
    if len(sys.argv) < 2: sys.exit(__doc__)
    nrep = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2].isdigit() else 2
    main(sys.argv[1], nrep, "--append" in sys.argv)
