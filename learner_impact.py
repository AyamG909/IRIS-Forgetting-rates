"""
LEARNER-LEVEL IMPACT OF THE NAIVE FIT, ON THE REAL MIX OF CARDS.   (31 Oct 2026)  BACKGROUND, NOT IN THE PAPER.

scheduler_cost.py shows the cost for three illustrative cells (10th, 50th, 90th percentile rate). This asks the
same question over the ACTUAL distribution of cells in the development data, weighted by how many cards each holds:

  1. Refit the corrected (within-cell, Gamma) model on development users exactly as robust.py does, and keep each
     cell's fitted rate level theta_c.
  2. A scheduler built on the NAIVE pooled fit (scheduler_cost.py constants) picks ONE interval for a target
     retention, because the naive model sees no difference between cards.
  3. If the corrected model is right, each cell actually delivers p_c(t_naive) = A*R(theta_c t) + B*(1 - R).
     Card-weighted over all cells, and per user, what retention does the learner really get?
  4. What interval WOULD hit the target for each cell? The spread of those intervals is the heterogeneity a
     one-size schedule ignores.

Assumptions, stated: the corrected model is true; one review ahead only (first review -> second); intervals are the
delay to the next review, not a full review history; the scheduler is idealised as knowing theta_c. Cells whose
theta_c sits on the grid boundary carry no rate information, so results are shown with and without them.
Development users only; the held-out 51 are not touched.

Usage: python3 learner_impact.py v3.csv
"""
import sys, os
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import robust as R
import fit_clean as FC
import scheduler_cost as SC
from fit_models import split_of
from userboot import fit_all
from inference import pieces
from runlog import log_run
from scipy.special import expit

TARGETS = [0.70, 0.75, 0.80]
TMAX = 36500.0


def invert(f, target, lo=1e-4, hi=1e5):
    return SC.invert(f, target, lo, hi)


def main(path):
    df = pd.read_csv(path, dtype={"learn_seq": str}).fillna({"learn_seq": ""})
    df = df[(df.elapsed_days >= 1) & (df.user.map(split_of) == "dev")]
    a = R.prep(df)
    ll, uniq, fitted, rowp, codes, n, s = fit_all(a)
    par = fitted["gamma"]
    k, A, B = np.exp(par[0]), expit(par[1]), expit(par[2])
    t = a.elapsed_days.values.astype(float)
    _, theta, _ = pieces(par, "gamma", codes, t, n, s, len(uniq))
    cells = pd.DataFrame({"cell": uniq, "theta": theta})
    cells["cards"] = np.bincount(codes, weights=n, minlength=len(uniq))
    cells["user"] = cells.cell.str.split("|").str[0]
    lo_edge, hi_edge = FC.TH[0] * 1.001, FC.TH[-1] * 0.999
    cells["boundary"] = (cells.theta <= lo_edge) | (cells.theta >= hi_edge)
    print(f"Refit on development users: Gamma k = {k:.3f}, A = {A:.3f}, B = {B:.3f}   "
          f"(scheduler_cost.py uses k {SC.C_K}, A {SC.C_A}, B {SC.C_B})")
    print(f"cells {len(cells)}  cards {int(cells.cards.sum())}  users {cells.user.nunique()}   "
          f"cells on the theta grid boundary {cells.boundary.mean():.1%} holding {cells.cards[cells.boundary].sum()/cells.cards.sum():.1%} of cards")
    print(f"naive model ceiling: best possible recall {SC.p_naive(0):.3f}; targets above it cannot be scheduled at all\n")

    def p_cell(tt, th):
        Rr = (1 + th * tt / k) ** (-k)
        return A * Rr + B * (1 - Rr)

    for tgt in TARGETS:
        tn = invert(SC.p_naive, tgt)
        cells["delivered"] = p_cell(tn, cells.theta.values)
        cells["t_right"] = [min(invert(lambda x, th=th: p_cell(x, th), tgt), TMAX) for th in cells.theta.values]
        print(f"=== target {tgt:.0%}: the naive scheduler waits {tn:.1f} days for every card ===")
        for label, sub in (("all cells", cells), ("boundary cells removed", cells[~cells.boundary])):
            w = sub.cards
            deliv = np.average(sub.delivered, weights=w)
            below60 = w[sub.delivered < 0.60].sum() / w.sum()
            below70 = w[sub.delivered < 0.70].sum() / w.sum()
            over = w[sub.delivered > tgt].sum() / w.sum()
            peru = sub.groupby("user").apply(lambda g: np.average(g.delivered, weights=g.cards), include_groups=False)
            print(f"  [{label}]  cards {int(w.sum())}")
            print(f"    retention actually delivered, card-weighted: {deliv:.1%}   (aimed for {tgt:.0%}; shortfall {100*(tgt-deliv):+.1f} pp)")
            print(f"    cards in cells delivering below 60%: {below60:.1%}   below 70%: {below70:.1%}   ABOVE target (over-reviewed): {over:.1%}")
            print(f"    per learner (card-weighted within user, {len(peru)} users): "
                  f"min {peru.min():.1%}  10th {peru.quantile(.1):.1%}  median {peru.median():.1%}  90th {peru.quantile(.9):.1%}  max {peru.max():.1%}")
            extra = (sub.cards * (tgt - sub.delivered)).groupby(sub.user).sum()
            cpu = sub.cards.groupby(sub.user).sum()
            print(f"    extra lapses per learner per review cycle vs the target (net): median {extra.median():.0f} "
                  f"of a median {cpu.median():.0f} cards  (10th {extra.quantile(.1):.0f}, 90th {extra.quantile(.9):.0f})")
        nb = cells[~cells.boundary]
        q = np.percentile(np.repeat(nb.t_right.values, nb.cards.values.astype(int)), [10, 25, 50, 75, 90])
        print(f"  the interval that WOULD hit {tgt:.0%}, card-weighted over non-boundary cells: "
              f"10th {q[0]:.1f} d  25th {q[1]:.1f} d  median {q[2]:.1f} d  75th {q[3]:.1f} d  90th {q[4]:.1f} d   "
              f"(naive: {tn:.1f} d for all)\n")

    log_run(script=__file__, seed=R.SEED, data=path,
            note="BACKGROUND learner-level impact of naive fit over the real dev cell mix; corrected model assumed true")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else sys.exit(__doc__))
