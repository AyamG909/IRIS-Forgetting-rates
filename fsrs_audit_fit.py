"""
FSRS AUDIT, PART 2: IS THE MISMATCH THE CURVE'S LEVEL OR ITS SHAPE?   (31 Oct 2026)  BACKGROUND, NOT IN THE PAPER.

fsrs_audit.py found that FSRS-6 with DEFAULT parameters predicts a steeper within-cell fall in recall with lateness
than the data show. Two explanations:
  LEVEL  -- the default initial stabilities are wrong for these heavy users (S too small makes any curve fall fast).
  SHAPE  -- the curve's form is wrong, whatever the stability.
Test: let the real FSRS optimizer fit its parameters on half of the development users (train), then audit the
other half (test) with both default and fitted parameters. The optimizer can move the level freely. If the
within-cell gap closes, it was level. If it stays, it is shape.

Items given to the optimizer: the learning reviews (same day, delta 0) followed by the first review at its realised
delay, rated Good if recalled and Again if not (the first-review rating itself is not in v3.csv, so Hard and Easy are
collapsed; stated limitation). As in fsrs_probe.py, items this short inform the initial stabilities; whether the
decay moves is reported, not assumed.
Users split by a fixed hash of the user id. Development users only; the 51 held-out users are not touched.

Usage: python3 fsrs_audit_fit.py v3.csv
"""
import sys, os, hashlib, time
import numpy as np, pandas as pd
import fsrs_rs_python as rs

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fsrs_audit as FA
from fit_models import split_of
from runlog import log_run


def half(u):
    return "train" if int(hashlib.md5(("audit|" + u).encode()).hexdigest(), 16) % 2 == 0 else "test"


def prepared(df):
    df = df[df.n_learn_days == 1].copy()
    df["cell"] = df.user + "|" + df.learn_seq + "|" + df.n_learn_days.astype(str)
    cs = df.groupby("cell").agg(n=("recalled", "size"), nd=("elapsed_days", "nunique"))
    ok = cs[(cs.n >= 30) & (cs.nd >= 3)].index
    d = df[df.cell.isin(ok)].copy()
    d["sched"] = d.groupby("cell").elapsed_days.transform(lambda x: x.mode().iat[0])
    d["overdue"] = d.elapsed_days - d.sched
    d["ob"] = pd.cut(d.overdue, FA.BINS, labels=FA.LABELS)
    return d


def predict(d, W):
    f = rs.FSRS(list(W)); cache = {}
    decay = W[20]; factor = 0.9 ** (1 / -decay) - 1
    S = d.learn_seq.map(lambda s: FA.stability_of(s, f, cache))
    return (1 + factor * d.elapsed_days / S) ** (-decay)


def audit(d, W, label):
    d = d.copy(); d["pred"] = predict(d, W)
    d = d[d.pred.notna()]
    cal = d.groupby("ob", observed=True).agg(obs=("recalled", "mean"), pred=("pred", "mean"))
    g = FA.ladder_rows(d); pt = FA.weighted(g)
    users = g.user.unique(); uidx = {u: i for i, u in enumerate(users)}; gu = g.user.map(uidx).values
    rng = np.random.default_rng(FA.SEED); draws = {b: [] for b in FA.LABELS}
    for _ in range(FA.NB):
        cnt = np.bincount(rng.integers(0, len(users), len(users)), minlength=len(users))
        for b, (o, p) in FA.weighted(g, cnt[gu]).items():
            draws[b].append(o - p)
    print(f"\n--- {label}: test users {d.user.nunique()}, cells {d.cell.nunique()}, cards {len(d)}")
    print("    bin      obs-recall  pred-recall | obs change  pred change  obs-pred   95% CI")
    for b in FA.LABELS:
        if b not in pt:
            continue
        o, p = pt[b]
        lo, hi = np.percentile(draws[b], [2.5, 97.5]) if b != "on time" else (0, 0)
        print(f"    {b:8s} {cal.loc[b,'obs']:10.4f} {cal.loc[b,'pred']:12.4f} | {100*o:+10.2f} {100*p:+12.2f} "
              f"{100*(o-p):+9.2f}   [{100*lo:+6.2f}, {100*hi:+6.2f}]")


def main(path):
    df = pd.read_csv(path, dtype={"learn_seq": str}).fillna({"learn_seq": ""})
    df = df[(df.elapsed_days >= 1) & (df.user.map(split_of) == "dev")].copy()
    df["half"] = df.user.map(half)
    tr, te = prepared(df[df.half == "train"]), prepared(df[df.half == "test"])
    print(f"train users {tr.user.nunique()} cards {len(tr)}   test users {te.user.nunique()} cards {len(te)}")
    items = []
    for seq, t, r in zip(tr.learn_seq, tr.elapsed_days, tr.recalled):
        rat = [int(x) for x in seq.split(",") if x]
        if not rat:
            continue
        items.append(rs.FSRSItem([rs.FSRSReview(x, 0) for x in rat] + [rs.FSRSReview(3 if r else 1, int(t))]))
    t0 = time.time()
    Wd = list(rs.DEFAULT_PARAMETERS)
    Wf = list(rs.FSRS(Wd).compute_parameters(items))
    print(f"optimizer fitted on {len(items)} train items in {time.time()-t0:.0f}s")
    print("  w0-w3 initial stability by rating  default", [round(x, 3) for x in Wd[:4]], " fitted", [round(x, 3) for x in Wf[:4]])
    print(f"  w20 decay                          default {Wd[20]:.4f}  fitted {Wf[20]:.4f}")
    print(f"  all parameters fitted: {[round(x, 4) for x in Wf]}")
    audit(te, Wd, "DEFAULT parameters")
    audit(te, Wf, "FITTED parameters (trained on the other half)")
    print("\nRead: obs-pred > 0 means recall fell LESS with lateness than FSRS predicted (FSRS too pessimistic about")
    print("late reviews). If the gap persists after fitting, the mismatch is in the curve's shape, not its level.")
    log_run(script=__file__, seed=FA.SEED, data=path,
            note="BACKGROUND audit part 2: FSRS optimizer fit on half of dev users, within-cell audit on the other half")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else sys.exit(__doc__))
