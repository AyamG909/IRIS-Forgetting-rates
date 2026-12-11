"""
PLACEBO / PERMUTATION TEST OF THE WITHIN-CELL ESTIMATOR.

The worry this answers: the within-cell model carries one free rate parameter per cell.
A sceptic can ask whether a model that flexible will report "heterogeneity" from any data
at all -- whether the +695 log-likelihood gain is signal or just a flexible model fitting
noise.

Test: destroy the real link between delay and recall while changing NOTHING else. Inside
each cell, permute the delays across cards at random. Cell sizes, the delay distribution,
the number of cells, the recall rate and the inclusion rule are all preserved exactly; only
the pairing of delay with outcome is broken. Then refit.

Prediction, written before running: if the estimator is sound, the heterogeneity gain
should collapse towards zero on permuted data. If it stays large, the gain is an artefact
of the model's flexibility and the real-data result cannot be trusted.

Usage: python3 placebo.py v3.csv [n_permutations]
"""
import sys, os, time, json
import numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fit_clean as FC
from fit_clean import MIN_CARDS, MIN_DELAYS
from fit_models import split_of
from runlog import log_run

FC.TH = np.exp(np.linspace(np.log(1e-7), np.log(20.0), 140))   # robust.py's widened grid
SEED = 20261008
STARTS = {"single": [logit(0.95), logit(0.15)],
          "gamma":  [np.log(0.5), logit(0.95), logit(0.15)]}


def cells_of(df):
    df = df.copy()
    df["cell"] = df.user + "|" + df.learn_seq + "|" + df.n_learn_days.astype(str)
    g = df.groupby("cell").agg(n=("recalled", "size"), nd=("elapsed_days", "nunique"))
    return df[df.cell.isin(g[(g.n >= MIN_CARDS) & (g.nd >= MIN_DELAYS)].index)]


def agg_fit(df, label):
    a = df.groupby(["cell", "elapsed_days"]).recalled.agg(["size", "sum"]).reset_index()
    codes, uniq = pd.factorize(a.cell); nc = len(uniq)
    t = a.elapsed_days.values.astype(float)
    n = a["size"].values.astype(float); s = a["sum"].values.astype(float)
    out = {}
    for m, x0 in STARTS.items():
        r = minimize(FC.nll, np.array(x0, float), args=(m, codes, t, n, s, nc),
                     method="Nelder-Mead",
                     options=dict(xatol=1e-4, fatol=1e-6, maxiter=900, maxfev=900))
        out[m] = r
    gain = out["single"].fun - out["gamma"].fun           # >0 means heterogeneity helps
    k = float(np.exp(out["gamma"].x[0]))
    print(f"  {label:22s} cells {nc:4d}  cards {int(n.sum()):>8,}  "
          f"gain {gain:>+10.1f}   k {k:>7.3f}", flush=True)
    return dict(label=label, cells=nc, cards=int(n.sum()), gain=float(gain), k=k,
                nll_single=float(out["single"].fun), nll_gamma=float(out["gamma"].fun))


def main(path, nperm=3):
    df = pd.read_csv(path, dtype={"learn_seq": str}).fillna({"learn_seq": ""})
    df = df[(df.elapsed_days >= 1) & (df.user.map(split_of) == "dev")]
    df = cells_of(df)
    print(f"{path}  DEV users  cells {df.cell.nunique():,}  cards {len(df):,}\n")

    rows = [agg_fit(df, "REAL data")]
    rng = np.random.default_rng(SEED)
    for i in range(nperm):
        p = df.copy()
        # permute delays WITHIN each cell: cell sizes, delay distribution and recall rate
        # are all preserved; only the delay-outcome pairing is destroyed
        p["elapsed_days"] = (p.groupby("cell", group_keys=False)["elapsed_days"]
                              .apply(lambda s: pd.Series(rng.permutation(s.values), index=s.index)))
        rows.append(agg_fit(p, f"permuted #{i+1}"))

    real = rows[0]["gain"]; perm = [r["gain"] for r in rows[1:]]
    print(f"\n  real gain {real:+,.1f}   permuted gains {['%+.1f' % g for g in perm]}")
    print(f"  mean permuted gain {np.mean(perm):+,.1f}  "
          f"({np.mean(perm)/real:.1%} of the real gain)")
    json.dump(rows, open("placebo_results.json", "w"), indent=1)
    log_run(script=__file__, seed=SEED, data=path,
            note=f"placebo: delays permuted within cells, {nperm} permutations; "
                 f"real gain {real:.1f}, mean permuted {np.mean(perm):.1f}",
            outputs=["placebo_results.json"])


if __name__ == "__main__":
    if len(sys.argv) < 2: sys.exit(__doc__)
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 3)
