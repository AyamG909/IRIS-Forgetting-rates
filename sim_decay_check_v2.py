"""
CAN FSRS RECOVER ITS DECAY (w20) FROM FIRST-REVIEW DATA?   Version 2.   SIMULATION ONLY, BACKGROUND CHECK.

Question. In fsrs_audit_fit the fitted decay (w20) stayed at FSRS's default 0.1542. Why?
Part A, the trainer's rule. Fit FSRS (fsrs-rs-python 0.9.3), starting from its defaults, to SHORT = learning + one
  review per card (the shape of v3.csv) and print WHICH parameters moved. In a smoke test on 11 Dec only w0-w3 (the
  starting stabilities) moved: the trainer uses one-review cards only for those, so the decay CANNOT move on
  first-review data, whatever the data say. If that holds here, the audit's decay staying at 0.1542 is a property
  of the trainer, not evidence about the true shape.
Part B, recovery. Fit to LONG = full histories (every prefix), same number of items, in a world with a KNOWN decay
  (0.10 and 0.50). Does the trainer recover the truth when it is allowed to fit the decay?

Changes from version 1 (8 Dec, AI cloud workspace, unlogged), each found when its constants were checked on 11 Dec:
  1. First press drawn from the real mix of all FOUR buttons in v3.csv.
     (v1: Again/Good/Easy = 0.25/0.65/0.10 with no stated reason, and no Hard.)
  2. Delay = true S x a lateness ratio resampled from v3.csv: actual delay / the cell's most common delay,
     delay >= 1 day, cell = user + learn_seq + n_learn_days, exactly as overdue.py.
     (v1: lognormal noise with sigma 0.8, no stated reason; real lateness is wider and half of it is exactly on time.)
  3. SHORT and LONG get the same number of items.
     (v1: SHORT 3,000 vs LONG 24,000. Kept equal for a fair comparison, though Part A shows SHORT can't move the
     decay at any size.)
  4. Logged with log_run.

Kept, stated as assumptions (not varied in this run):
  * After the first press, a review is Again (fail) or Good (pass) only. FSRS's fit treats Again as fail and every
    other button as pass, the same as this project's recalled = rating >= 2; which pass button is pressed only
    changes the next stability.
  * 3,000 long-history cards x 8 reviews = 24,000 items in each fit.
  * Real lateness ratios are measured against Anki's interval, not true stability: used for the realistic SHAPE of
    lateness (many on time, a long late tail), not as a claim about true stability.
  * Two truths, one on each side of the default 0.1542 (0.10 and 0.50), so "stuck at the default" and "recovered"
    can't be confused.
  * Grade mix and lateness are read from DEVELOPMENT users only (split_of, as fsrs_audit.py). No recall outcome is
    read. The 51 held-out users are not touched.

Usage:  python3 sim_decay_check_v2.py v3.csv [SEED]      (default seed 20261208, the v1 seed)
"""
import sys, os, time
import numpy as np, pandas as pd
import fsrs_rs_python as rs

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from runlog import log_run
from fit_models import split_of

if len(sys.argv) < 2: sys.exit(__doc__)
DATA = sys.argv[1]
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 20261208
TRUTHS = [0.10, 0.50]
N_CARDS, N_REV = 3000, 8                      # LONG: 3,000 cards x 8 reviews; SHORT: 24,000 cards x 1 review
DEFAULTS = list(rs.DEFAULT_PARAMETERS)
DEFAULT_DECAY = round(DEFAULTS[20], 4)

# ---------- 1. Real first-press mix and real lateness, development users only ----------
df = pd.read_csv(DATA, usecols=["user", "learn_seq", "n_learn_days", "elapsed_days"],
                 dtype={"learn_seq": str}).fillna({"learn_seq": ""})
df = df[df.user.map(split_of) == "dev"].copy()
print(f"development users: {df.user.nunique()}   cards: {len(df)}")

first = df.learn_seq.str[:1]
first = first[first != ""].astype(int)
counts = first.value_counts().reindex([1, 2, 3, 4], fill_value=0)
P_FIRST = (counts / counts.sum()).values
print("\nfirst press (from data):")
for g, name in zip([1, 2, 3, 4], ["Again", "Hard", "Good", "Easy"]):
    print(f"  {name:5s} {int(counts[g]):8d}   {P_FIRST[g-1]:.3f}")

d = df[df.elapsed_days >= 1].copy()
d["cell"] = d.user + "|" + d.learn_seq + "|" + d.n_learn_days.astype(str)
mode = d.groupby("cell").elapsed_days.agg(lambda x: x.mode().iat[0]).rename("sched")
d = d.join(mode, on="cell")
RATIOS = (d.elapsed_days / d.sched).values
q = np.quantile(RATIOS, [0.05, 0.25, 0.5, 0.75, 0.95])
print(f"\nlateness ratio = actual delay / cell's most common delay  ({len(RATIOS)} cards)")
print(f"  exactly on time: {(RATIOS == 1).mean():.3f}   quantiles 5/25/50/75/95%: " + " / ".join(f"{v:.2f}" for v in q)
      + f"   max {RATIOS.max():.1f}   sd of log: {np.log(RATIOS).std():.3f}")

# ---------- 2. Simulated world with a known decay ----------
def true_recall(t, S, decay):
    fac = 0.9 ** (1 / -decay) - 1             # makes recall exactly 90% at t = S, FSRS-6's definition of S
    return (1 + fac * t / S) ** (-decay)

def simulate(decay, rng):
    truth = rs.FSRS(list(rs.DEFAULT_PARAMETERS)[:20] + [decay])
    def first_press():
        return rs.FSRSReview(int(rng.choice([1, 2, 3, 4], p=P_FIRST)), 0)
    def next_review(revs):
        S = truth.memory_state(rs.FSRSItem(revs)).stability
        t = max(1, int(round(S * rng.choice(RATIOS))))
        passed = rng.random() < true_recall(t, S, decay)
        return rs.FSRSReview(3 if passed else 1, t), passed
    long_, recalls = [], []
    for _ in range(N_CARDS):
        revs = [first_press()]
        for _ in range(N_REV):
            revs.append(next_review(revs)[0])
            long_.append(rs.FSRSItem(list(revs)))          # every prefix: first press + 1, 2, ..., 8 reviews
    short = []
    for _ in range(N_CARDS * N_REV):                       # same number of items as LONG
        revs = [first_press()]
        r, passed = next_review(revs); recalls.append(passed)
        short.append(rs.FSRSItem(revs + [r]))
    return short, long_, float(np.mean(recalls))

# ---------- 3. Fit FSRS from its defaults to each, and compare the decay ----------
print(f"\nseed {SEED}   default decay {DEFAULT_DECAY}   items per fit {N_CARDS * N_REV}")
print(f"{'truth':>6s}  {'fit':6s}  {'items':>6s}  {'fitted decay':>12s}  {'seconds':>7s}")
results = []
for decay in TRUTHS:
    rng = np.random.default_rng(SEED)
    short, long_, rec = simulate(decay, rng)
    for name, items in [("SHORT", short), ("LONG", long_)]:
        t0 = time.time()
        W = rs.FSRS(list(rs.DEFAULT_PARAMETERS)).compute_parameters(items)
        moved = [i for i in range(21) if abs(W[i] - DEFAULTS[i]) > 1e-6]
        results.append((decay, name, len(items), W[20]))
        print(f"{decay:6.2f}  {name:6s}  {len(items):6d}  {W[20]:12.4f}  {time.time() - t0:7.1f}   "
              f"parameters moved: {', '.join('w%d' % i for i in moved) or 'none'}", flush=True)
    print(f"        (simulated first-review recall, SHORT: {rec:.3f})")

print("\nReading. Part A: if SHORT moved only w0-w3, the trainer never fits the decay from one-review cards, so the "
      "audit's 0.1542 says nothing about the true shape. Part B: LONG close to the truth in BOTH runs -> the trainer "
      "can recover the decay once histories are longer. Anything else: report exactly what happened.")
log_run(script=__file__, seed=SEED, data=DATA,
        note="FSRS decay recoverability v2 (simulation): " + "; ".join(f"truth {a} {b} {d:.4f}" for a, b, c, d in results),
        outputs=["sim_decay_check_v2_output.txt"])
