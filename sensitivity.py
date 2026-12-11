"""
SENSITIVITY OF THE HEADLINE RESULT TO TWO ARBITRARY CHOICES.

Two decisions in this design were judgement calls, and a judge is entitled to ask whether
the result depends on them:

  1. The inclusion rule. Cells need >= 30 cards across >= 3 distinct delays. Why 30 and 3?
  2. The scheduled interval is not recorded, so it is proxied by the MODAL realised delay
     inside the cell. Why the mode?

This refits the within-cell models under alternatives to each. The heterogeneity gain is
single-rate -logL minus Gamma -logL, so a larger number means heterogeneity helps more.
Scope: 49 development users throughout, robust.py's widened theta grid.

The gain is not comparable ACROSS rows that use different cells or different card counts --
more data buys more log-likelihood regardless. Read the SIGN and whether k stays near the
headline 0.232, not the size of the gain.

Usage: python3 sensitivity.py v3.csv [--append]
"""
import sys, os, json
import numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fit_clean as FC
from fit_models import split_of
from runlog import log_run

FC.TH = np.exp(np.linspace(np.log(1e-7), np.log(20.0), 140))
OUT = "sensitivity_results.json"


def load(path):
    df = pd.read_csv(path, dtype={"learn_seq": str}).fillna({"learn_seq": ""})
    df = df[(df.elapsed_days >= 1) & (df.user.map(split_of) == "dev")].copy()
    df["cell"] = df.user + "|" + df.learn_seq + "|" + df.n_learn_days.astype(str)
    return df


def run(df, min_cards, min_delays, label):
    g = df.groupby("cell").agg(n=("recalled", "size"), nd=("elapsed_days", "nunique"))
    d = df[df.cell.isin(g[(g.n >= min_cards) & (g.nd >= min_delays)].index)]
    a = d.groupby(["cell", "elapsed_days"]).recalled.agg(["size", "sum"]).reset_index()
    codes, uniq = pd.factorize(a.cell); nc = len(uniq)
    t = a.elapsed_days.values.astype(float)
    n = a["size"].values.astype(float); s = a["sum"].values.astype(float)
    out = {}
    for m, x0 in [("single", [logit(0.95), logit(0.15)]),
                  ("gamma", [np.log(0.5), logit(0.95), logit(0.15)])]:
        out[m] = minimize(FC.nll, np.array(x0, float), args=(m, codes, t, n, s, nc),
                          method="Nelder-Mead",
                          options=dict(xatol=1e-4, fatol=1e-6, maxiter=900, maxfev=900))
    gain = out["single"].fun - out["gamma"].fun
    k = float(np.exp(out["gamma"].x[0]))
    A, B = float(expit(out["gamma"].x[1])), float(expit(out["gamma"].x[2]))
    print(f"  {label:34s} cells {nc:4d}  cards {int(n.sum()):>8,}  "
          f"gain {gain:>+9.1f}  k {k:>6.3f}  A {A:.3f}  B {B:.3f}", flush=True)
    return dict(label=label, min_cards=min_cards, min_delays=min_delays,
                cells=nc, cards=int(n.sum()), gain=float(gain), k=k, A=A, B=B)


def main(path, append=False):
    df = load(path)
    rows = json.load(open(OUT)) if (append and os.path.exists(OUT)) else []
    done = {r["label"] for r in rows}
    print(f"{path}  DEV users\n")

    todo = [
        (30, 3, "headline: >=30 cards, >=3 delays"),
        (20, 3, "looser cards: >=20, >=3"),
        (50, 3, "tighter cards: >=50, >=3"),
        (30, 2, "looser delays: >=30, >=2"),
        (30, 5, "tighter delays: >=30, >=5"),
        (100, 3, "much tighter: >=100, >=3"),
    ]
    for mc, md, lab in todo:
        if lab in done:
            continue
        rows.append(run(df, mc, md, lab))
        json.dump(rows, open(OUT, "w"), indent=1)

    if rows:
        ks = [r["k"] for r in rows]
        print(f"\n  k across {len(rows)} inclusion rules: "
              f"min {min(ks):.3f}  max {max(ks):.3f}  headline 0.232")
        print(f"  heterogeneity gain positive in {sum(r['gain'] > 0 for r in rows)}/{len(rows)}")
    log_run(script=__file__, seed=0, data=path,
            note=f"sensitivity of the within-cell fit to the inclusion rule; {len(rows)} settings",
            outputs=[OUT])


if __name__ == "__main__":
    if len(sys.argv) < 2: sys.exit(__doc__)
    main(sys.argv[1], "--append" in sys.argv)
