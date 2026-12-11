"""
Does the scheduler actually assign the delay from the card's learning history?

Everything else in this project treats that as established — the simulation reproduces the symptom from
it, and derivation 4 assumes it. But until this script it had never been MEASURED in the real logs; it was
an inference from how SM-2 and FSRS are documented to work. This measures it directly.

Four questions, in order of how much weight they can carry:

  (1) CONCENTRATION. Within a cell, what share of cards sit at a single delay? If the scheduler assigns the
      interval deterministically from the history, that share should be near 1.
      NOTE: this is PARTLY DEFINITIONAL — the modal delay is by construction the most common one — so it is
      reported as context, not evidence. The three below are not definitional.

  (2) THE MAPPING. Which scheduled interval does each learning history receive? If delay encodes the
      history, distinct histories should land on distinct intervals.

  (3) SAME DELAY, DIFFERENT DIFFICULTY. Among cards reviewed at a FIXED delay of one day, does recall
      differ by learning history? If so, delay does not pin down difficulty, so pooling across delays
      mixes difficulty levels.

  (4) THE CONFOUNDING, IN ONE NUMBER. Across histories, correlate the interval the scheduler assigned with
      the recall achieved at it. Positive means longer intervals go to easier cards, which is the sign that
      inverts the pooled curve.

(2)-(4) use ON-TIME cards only, so the realised delay IS the scheduled interval and lateness cannot
contaminate the comparison.

Usage: python3 mechanism.py v3.csv [min_cards_per_history]
"""
import sys, os
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from runlog import log_run

MIN_CARDS = 30        # cards per cell, matching overdue.py
MIN_DELAYS = 3        # distinct delays per cell, matching overdue.py
MIN_HIST = int(sys.argv[2]) if len(sys.argv) > 2 else 2000   # on-time cards per history for (4)

path = sys.argv[1]
df = pd.read_csv(path, dtype={"learn_seq": str}).fillna({"learn_seq": ""})
df = df[df.elapsed_days >= 1].copy()
df["cell"] = df.user + "|" + df.learn_seq + "|" + df.n_learn_days.astype(str)

# scheduled interval = modal realised delay in the cell, as everywhere else in this project
mode = df.groupby("cell").elapsed_days.agg(lambda x: x.mode().iat[0]).rename("sched")
df = df.join(mode, on="cell")
df["overdue"] = df.elapsed_days - df.sched

cs = df.groupby("cell").agg(n=("recalled", "size"), nd=("elapsed_days", "nunique"))
ok = cs[(cs.n >= MIN_CARDS) & (cs.nd >= MIN_DELAYS)].index
d = df[df.cell.isin(ok)].copy()
print(f"data {os.path.basename(path)}   users {df.user.nunique()}   cards {len(df)}")
print(f"usable cells (>={MIN_CARDS} cards, >={MIN_DELAYS} delays): {len(ok)}  holding {len(d)} cards")

# ---------------------------------------------------------------- (1) concentration
share = d.groupby("cell").apply(
    lambda g: (g.elapsed_days == g.sched.iat[0]).mean(), include_groups=False)
print("\n(1) CONCENTRATION — share of a cell's cards sitting at its single modal delay")
print(f"    median {share.median():.3f}   mean {share.mean():.3f}   "
      f"10th pct {share.quantile(0.10):.3f}   90th pct {share.quantile(0.90):.3f}")
print("    PARTLY DEFINITIONAL (the mode is the most common delay by construction). Context, not evidence.")

# ---------------------------------------------------------------- on-time only from here
on = d[d.overdue == 0].copy()
print(f"\non-time cards used for (2)-(4): {len(on)}")

# ---------------------------------------------------------------- (2) the mapping
print(f"\n(2) THE MAPPING — scheduled interval and recall by learning history "
      f"(histories with >={MIN_HIST} on-time cards)")
h = (on.groupby("learn_seq")
       .agg(cards=("recalled", "size"),
            median_sched=("sched", "median"),
            mean_sched=("sched", "mean"),
            recall=("recalled", "mean"))
       .query(f"cards >= {MIN_HIST}")
       .sort_values("median_sched"))
print(h.round(3).to_string())

# ---------------------------------------------------------------- (3) same delay, different difficulty
print("\n(3) SAME DELAY, DIFFERENT DIFFICULTY — recall at a FIXED one-day delay, by learning history")
one = on[on.elapsed_days == 1]
h1 = (one.groupby("learn_seq").recalled.agg(["mean", "size"])
         .query("size >= 500").sort_values("mean"))
if len(h1):
    print(h1.round(3).to_string())
    print(f"    range: {h1['mean'].min():.3f} ({h1['mean'].idxmin()}) to "
          f"{h1['mean'].max():.3f} ({h1['mean'].idxmax()})  "
          f"= {100 * (h1['mean'].max() - h1['mean'].min()):.1f} points at the SAME delay")
else:
    print("    no history reaches 500 on-time cards at exactly one day")

# ---------------------------------------------------------------- (4) the confounding, one number
print("\n(4) THE CONFOUNDING — correlation between the interval assigned and the recall achieved at it")
if len(h) >= 3:
    r_med = np.corrcoef(h.median_sched, h.recall)[0, 1]
    r_mean = np.corrcoef(h.mean_sched, h.recall)[0, 1]
    rw = np.cov(h.median_sched, h.recall, aweights=h.cards)[0, 1] / np.sqrt(
        np.cov(h.median_sched, h.median_sched, aweights=h.cards)[0, 1] *
        np.cov(h.recall, h.recall, aweights=h.cards)[0, 1])
    print(f"    corr(median scheduled interval, recall) = {r_med:+.3f}   over {len(h)} histories")
    print(f"    corr(mean scheduled interval,   recall) = {r_mean:+.3f}")
    print(f"    card-weighted, median interval          = {rw:+.3f}")
    print("    POSITIVE means the scheduler sends longer intervals to easier cards.")
    print("    That is the sign that inverts the pooled forgetting curve.")
else:
    print(f"    fewer than 3 histories reach {MIN_HIST} on-time cards; lower the threshold")

print("\nReading: (2), (3) and (4) are the non-definitional evidence. Quote the mapping and the correlation.")

log_run(script=__file__, seed=0, data=path,
        note=f"mechanism check: does delay encode learning history? min_hist={MIN_HIST}",
        outputs=[])
