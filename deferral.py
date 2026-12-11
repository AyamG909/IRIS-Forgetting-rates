"""
IS LATENESS A DAY-LEVEL EVENT OR A PER-CARD CHOICE?   (31 Oct 2026)

THE THREAT THIS ANSWERS. The identification assumes that, inside a cell, residual variation in the realised
delay comes from the learner reviewing late for reasons unrelated to the individual card. falsify.py already
tested a different threat (that a backlog DAY is bad for recall for its own reasons). It did not test whether
the learner CHOOSES WHICH CARDS to postpone. If someone defers the cards they expect to find hard, overdueness
is selected on difficulty and part of the ladder is selection, not forgetting.

THE TEST. A card's due day is last_learn_day + the cell's scheduled interval, so overdue = review_day - due_day
(identical to the overdueness used everywhere else). Group cards by (user, due day): these were all supposed to
be reviewed on the same calendar day by the same person.
  (1) DECOMPOSITION. Split the variance of overdueness into between-group and within-group. If lateness is a
      day-level event -- the person did not study that day -- every card due that day carries the same
      overdueness and per-card deferral is ruled out mechanically.
  (2) RESIDUAL SELECTION. Where there IS within-day spread, ask whether it tracks the card's own difficulty,
      measured BEFORE the review by the learning history (number of Again presses in learning, and number of
      learning reviews). A within-group (fixed-effect) slope near zero means the late cards were no harder.

This is a design check on the data-generating process. It uses no recall outcome, so it is not a hypothesis
test and carries no pre-registered prediction. Development users only for the slope; the decomposition is
also reported on all 100 users as context, as the ladder is.

Usage: python3 deferral.py v3.csv
"""
import sys, os
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import robust as R
from fit_models import split_of
from runlog import log_run

NB = 1000


def build(df):
    d = df[df.elapsed_days >= 1].copy()
    d["cell"] = d.user + "|" + d.learn_seq + "|" + d.n_learn_days.astype(str)
    g = d.groupby("cell").agg(n=("recalled", "size"), nd=("elapsed_days", "nunique"))
    ok = g[(g.n >= R.MIN_CARDS) & (g.nd >= R.MIN_DELAYS)].index
    d["usable"] = d.cell.isin(ok)
    d["sched"] = d.groupby("cell").elapsed_days.transform(lambda x: x.mode().iat[0])
    d["overdue"] = d.elapsed_days - d.sched
    d["due_day"] = d.last_learn_day + d.sched
    d["grp"] = d.user + "|" + d.due_day.astype(str)
    d["n_again"] = d.learn_seq.str.count("1")
    return d


def decompose(d, label):
    """between vs within (user, due day) variance of overdueness; groups of >= 2 cards."""
    sz = d.groupby("grp").overdue.transform("size")
    m = d[sz >= 2].copy()
    if not len(m):
        print(f"  {label}: no multi-card groups"); return
    gm = m.groupby("grp").overdue.transform("mean")
    grand = m.overdue.mean()
    ss_between = float(((gm - grand) ** 2).sum())
    ss_within = float(((m.overdue - gm) ** 2).sum())
    ss_total = ss_between + ss_within
    ident = m.groupby("grp").overdue.nunique().eq(1)
    card_in_ident = m.grp.map(ident).mean()
    print(f"  {label}")
    print(f"    cards in multi-card groups {len(m)} of {len(d)} ({len(m)/len(d):.1%});  groups {m.grp.nunique()}; "
          f"median group size {int(m.groupby('grp').size().median())}")
    print(f"    variance of overdueness BETWEEN groups {ss_between/ss_total:.3f}   WITHIN groups {ss_within/ss_total:.3f}")
    print(f"    groups where every card has the SAME overdueness: {ident.mean():.1%} of groups, "
          f"holding {card_in_ident:.1%} of these cards")
    print(f"    sd of overdueness: overall {m.overdue.std():.2f} d   within group {np.sqrt(ss_within/len(m)):.2f} d")


def fe_slope(m, xcol):
    """within-(user,due day) slope of overdueness on a pre-review difficulty measure."""
    x = m[xcol].values.astype(float); y = m.overdue.values.astype(float)
    code = pd.factorize(m.grp)[0]
    xb = np.bincount(code, weights=x) / np.bincount(code)
    yb = np.bincount(code, weights=y) / np.bincount(code)
    xd, yd = x - xb[code], y - yb[code]
    den = float((xd * xd).sum())
    return (float((xd * yd).sum()) / den if den > 0 else np.nan), xd, yd, den


def selection(d, label):
    """Among cards due the same day, are the late ones the harder ones?"""
    sz = d.groupby("grp").overdue.transform("size")
    m = d[sz >= 2].copy()
    print(f"  {label}: cards {len(m)}  groups {m.grp.nunique()}")
    for xcol, unit in (("n_again", "per extra Again in learning"), ("n_learn_rows", "per extra learning review")):
        varies = m.groupby("grp")[xcol].nunique().gt(1)
        m2 = m[m.grp.map(varies)]
        if not len(m2):
            print(f"    {xcol}: no group varies in this measure"); continue
        b, xd, yd, den = fe_slope(m2, xcol)
        # between-group slope for contrast: same regression on group means
        gm = m2.groupby("grp").agg(x=(xcol, "mean"), y=("overdue", "mean"), w=("overdue", "size"))
        bx, by = gm.x - np.average(gm.x, weights=gm.w), gm.y - np.average(gm.y, weights=gm.w)
        bb = float((gm.w * bx * by).sum() / (gm.w * bx * bx).sum()) if (gm.w * bx * bx).sum() > 0 else np.nan
        # user-clustered bootstrap of the within slope
        users = m2.user.values
        ucode, uuniq = pd.factorize(users); nu = len(uuniq)
        idx_by_u = [np.where(ucode == i)[0] for i in range(nu)]
        rng = np.random.default_rng(R.SEED)
        draws = []
        for _ in range(NB):
            pick = np.concatenate([idx_by_u[i] for i in rng.integers(0, nu, nu)])
            mm = m2.iloc[pick]
            bo, _, _, dn = fe_slope(mm, xcol)
            if dn > 0:
                draws.append(bo)
        lo, hi = np.percentile(draws, [2.5, 97.5])
        print(f"    {xcol:13s} cards {len(m2):7d}  groups {m2.grp.nunique():6d}  "
              f"WITHIN-day slope {b:+.3f} d {unit}  95% CI [{lo:+.3f}, {hi:+.3f}]   (between-day slope {bb:+.3f})")


def main(path):
    df = pd.read_csv(path, dtype={"learn_seq": str}).fillna({"learn_seq": ""})
    d = build(df)
    print("Overdueness and due day are defined exactly as in overdue.py: due day = last_learn_day + the cell's")
    print("modal realised delay; overdue = review_day - due day. No recall outcome is used anywhere below.\n")

    print("(1) WHERE DOES LATENESS LIVE? variance of overdueness between vs within (user, due day)")
    decompose(d[d.usable], "estimation sample (cards in usable cells), all 100 users")
    decompose(d, "all cards, all 100 users")
    dev = d[d.user.map(split_of) == "dev"]
    decompose(dev[dev.usable], "estimation sample, development users only")

    print("\n(2) AMONG CARDS DUE THE SAME DAY, ARE THE LATE ONES THE HARDER ONES?")
    print("    difficulty measured before the review by the learning history. A slope near zero means no")
    print("    per-card deferral on difficulty. Bootstrap resamples USERS.")
    selection(dev[dev.usable], "development users, estimation sample")

    log_run(script=__file__, seed=R.SEED, data=path,
            note="design check: is lateness a day-level event or per-card deferral on difficulty? no outcome used")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else sys.exit(__doc__))
