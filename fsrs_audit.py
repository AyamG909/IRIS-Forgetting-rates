"""
DOES FSRS GET THE CLEAN OVERDUENESS DECLINE RIGHT?   (31 Oct 2026)  BACKGROUND AUDIT, NOT IN THE PAPER.

The project's overdueness ladder measures how recall falls with lateness INSIDE cells where the scheduler's choice
is fixed -- variation the scheduler did not choose. FSRS (the scheduler built into Anki since 23.10) predicts recall
from a memory state. Inside a cell every card has the same learning history, so FSRS gives every card the same
starting state, and its predicted recall then varies ONLY with the realised delay, through its forgetting curve
R(t, S) = (1 + FACTOR * t / S) ** (-DECAY).

So within cells, FSRS's predicted fall with overdueness is a pure test of its curve SHAPE against variation the
scheduler did not pick. If FSRS predicts the observed within-cell decline, its curve holds up off-schedule. If it
predicts a shallower decline, it overstates recall for late reviews, which is exactly where late learners are.

Design choices, stated:
  * FSRS-6 DEFAULT parameters (what a new Anki user starts with). Per-user optimised parameters could differ.
  * Only cells whose learning happened on ONE day (n_learn_days == 1), so every learning review is same-day and the
    memory state is a function of the rating sequence alone. fsrs-rs computes it.
  * Cells, bins and weighting exactly as overdue.py (>= 30 cards, >= 3 delays, scheduled interval = modal delay,
    each cell's change weighted by min(cards in bin, on-time cards)).
  * Development users only. The 51 held-out users are not touched. Bootstrap resamples users.
  * recalled = rating >= 2, matching both this project and FSRS (Hard counts as a pass).

Usage: python3 fsrs_audit.py v3.csv
"""
import sys, os
import numpy as np, pandas as pd
import fsrs_rs_python as rs

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fit_models import split_of
from runlog import log_run

BINS = [-100000, -1, 0, 1, 3, 7, 14, 30, 100000]
LABELS = ["early", "on time", "1", "2-3", "4-7", "8-14", "15-30", "31+"]
NB = 500
SEED = 20261008
W = list(rs.DEFAULT_PARAMETERS)
DECAY = W[20]
FACTOR = 0.9 ** (1 / -DECAY) - 1


def stability_of(seq, f, cache):
    if seq not in cache:
        rat = [int(x) for x in seq.split(",") if x]
        cache[seq] = f.memory_state(rs.FSRSItem([rs.FSRSReview(r, 0) for r in rat])).stability if rat else np.nan
    return cache[seq]


def ladder_rows(d):
    """per (cell, bin) rows with obs/pred means, sizes and the cell's on-time baselines."""
    base = d[d.overdue == 0].groupby("cell").agg(p0=("recalled", "mean"), q0=("pred", "mean"), n0=("recalled", "size"))
    g = d.groupby(["cell", "ob"], observed=True).agg(obs=("recalled", "mean"), pred=("pred", "mean"),
                                                     size=("recalled", "size"), user=("user", "first")).reset_index()
    g = g.join(base, on="cell").dropna(subset=["p0"])
    g["w"] = np.minimum(g["size"], g.n0)
    g["d_obs"] = g.obs - g.p0
    g["d_pred"] = g.pred - g.q0
    return g


def weighted(g, mult=None):
    w = g.w.values * (1 if mult is None else mult)
    out = {}
    for b in LABELS:
        m = (g.ob == b).values
        if w[m].sum() > 0:
            out[b] = (np.average(g.d_obs.values[m], weights=w[m]), np.average(g.d_pred.values[m], weights=w[m]))
    return out


def main(path):
    df = pd.read_csv(path, dtype={"learn_seq": str}).fillna({"learn_seq": ""})
    df = df[(df.elapsed_days >= 1) & (df.user.map(split_of) == "dev")].copy()
    n_all = len(df)
    df = df[df.n_learn_days == 1].copy()
    print(f"development cards {n_all}; learned within one day (n_learn_days == 1): {len(df)} ({len(df)/n_all:.1%})")
    df["cell"] = df.user + "|" + df.learn_seq + "|" + df.n_learn_days.astype(str)
    cs = df.groupby("cell").agg(n=("recalled", "size"), nd=("elapsed_days", "nunique"))
    ok = cs[(cs.n >= 30) & (cs.nd >= 3)].index
    d = df[df.cell.isin(ok)].copy()
    d["sched"] = d.groupby("cell").elapsed_days.transform(lambda x: x.mode().iat[0])
    d["overdue"] = d.elapsed_days - d.sched
    d["ob"] = pd.cut(d.overdue, BINS, labels=LABELS)
    f = rs.FSRS(W); cache = {}
    d["S"] = d.learn_seq.map(lambda s: stability_of(s, f, cache))
    d = d[d.S.notna() & (d.S > 0)]
    d["pred"] = (1 + FACTOR * d.elapsed_days / d.S) ** (-DECAY)
    print(f"usable cells {d.cell.nunique()}  cards {len(d)}  users {d.user.nunique()}  distinct learning sequences {len(cache)}")
    print(f"FSRS-6 default: DECAY {DECAY}, FACTOR {FACTOR:.4f}\n")

    print("(1) ABSOLUTE CALIBRATION by overdueness bin (mean recall, card-weighted, pooled over cells)")
    cal = d.groupby("ob", observed=True).agg(observed=("recalled", "mean"), fsrs_predicted=("pred", "mean"), cards=("recalled", "size"))
    cal["obs - pred"] = cal.observed - cal.fsrs_predicted
    print(cal.round(4).to_string(), "\n")

    print("(2) WITHIN-CELL DECLINE vs the same cell's on-time recall (overdue.py weighting), percentage points")
    g = ladder_rows(d)
    point = weighted(g)
    users = g.user.unique(); uidx = {u: i for i, u in enumerate(users)}
    gu = g.user.map(uidx).values
    rng = np.random.default_rng(SEED)
    draws = {b: [] for b in LABELS}
    for _ in range(NB):
        cnt = np.bincount(rng.integers(0, len(users), len(users)), minlength=len(users))
        r = weighted(g, cnt[gu])
        for b, (o, p) in r.items():
            draws[b].append(o - p)
    rows = []
    for b in LABELS:
        if b not in point or b == "on time":
            continue
        o, p = point[b]
        lo, hi = np.percentile(draws[b], [2.5, 97.5])
        rows.append((b, 100 * o, 100 * p, 100 * (o - p), 100 * lo, 100 * hi, int(g[g.ob == b]["size"].sum())))
    out = pd.DataFrame(rows, columns=["overdue", "observed change", "FSRS-predicted change", "obs - pred",
                                      "CI low", "CI high", "cards"])
    print(out.round(2).to_string(index=False))
    print("\nRead: 'obs - pred' < 0 means recall actually fell FURTHER with lateness than FSRS predicted, i.e. FSRS is")
    print("too optimistic about late reviews. CI from a user-level bootstrap.")
    log_run(script=__file__, seed=SEED, data=path,
            note="BACKGROUND audit: FSRS-6 default curve vs within-cell overdueness decline, dev users, n_learn_days==1")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else sys.exit(__doc__))
