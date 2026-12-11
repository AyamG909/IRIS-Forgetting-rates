"""
A SECOND OUTCOME THAT IS NOT SELF-GRADED: RETRIEVAL LATENCY.

The sharpest criticism of this project is that the outcome is the learner's own button
press. Rating >= 2 is self-reported, so a sceptic can say the lateness gradient is a shift
in grading leniency rather than forgetting.

Response time is not self-reported. It is measured by the application. If recall is
genuinely weaker on cards reviewed late, then among cards the learner DID recall
successfully, retrieval should take longer when the card is more overdue -- a standard
signature of weaker memory. A grading-leniency story does not predict that.

Design matches the rest of the project: comparisons are made WITHIN cells
(user, learning rating sequence, number of learning days), against that cell's own
on-time median, so between-user and between-card differences cannot drive the result.
Medians are used throughout because review durations have a long right tail (a learner
who walks away mid-review).

Usage: python3 latency.py v3.csv [cap_ms]
"""
import sys, os
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fit_clean import MIN_CARDS, MIN_DELAYS
from runlog import log_run

OD_BINS = [-100000, -1, 0, 1, 3, 7, 14, 30, 100000]
OD_LAB = ["early", "on time", "1 d", "2-3", "4-7", "8-14", "15-30", "31+"]


def table(df, label, cap):
    d = df[(df.duration_ms > 0) & (df.duration_ms <= cap)].copy()
    if not len(d):
        print(f"\n{label}: no usable durations"); return None
    base = (d[d.overdue == 0].groupby("cell").duration_ms.median()
            .rename("base_ms"))
    d = d.join(base, on="cell").dropna(subset=["base_ms"])
    d["b"] = pd.cut(d.overdue, OD_BINS, labels=OD_LAB)
    g = d.groupby("b", observed=True).apply(
        lambda x: pd.Series({
            "median_ms": x.duration_ms.median(),
            "vs on-time (ms)": (x.duration_ms - x.base_ms).median(),
            "vs on-time (%)": 100 * ((x.duration_ms - x.base_ms) / x.base_ms).median(),
            "cards": len(x)}), include_groups=False)
    print(f"\n{label}   ({int(g.cards.sum()):,} cards, {d.cell.nunique():,} cells)")
    print(g.round(1).to_string())
    return g


def main(path, cap=60000):
    df = pd.read_csv(path, dtype={"learn_seq": str}).fillna({"learn_seq": ""})
    df = df[df.elapsed_days >= 1].copy()
    df["cell"] = df.user + "|" + df.learn_seq + "|" + df.n_learn_days.astype(str)
    g = df.groupby("cell").agg(n=("recalled", "size"), nd=("elapsed_days", "nunique"))
    df = df[df.cell.isin(g[(g.n >= MIN_CARDS) & (g.nd >= MIN_DELAYS)].index)]
    df = df.join(df.groupby("cell").elapsed_days.agg(lambda x: x.mode().iat[0])
                   .rename("sched"), on="cell")
    df["overdue"] = df.elapsed_days - df.sched

    ok = df.duration_ms > 0
    print(f"{path}: {len(df):,} cards in {df.cell.nunique():,} cells; "
          f"{ok.sum():,} have a recorded duration ({ok.mean():.1%}); "
          f"outliers above {cap:,} ms dropped")

    a = table(df, "ALL cards", cap)
    b = table(df[df.recalled == 1], "RECALLED cards only  <- the test that matters", cap)
    c = table(df[df.recalled == 0], "FAILED cards only", cap)

    if b is not None:
        on = b.loc["on time", "vs on-time (%)"] if "on time" in b.index else 0.0
        far = b.loc["31+", "vs on-time (%)"] if "31+" in b.index else float("nan")
        print(f"\nReading: among cards the learner DID recall, retrieval at 31+ days overdue "
              f"takes {far:+.1f}% longer than the same cell's on-time cards.")
        print("A change in grading leniency does not predict slower retrieval on successes.")
    log_run(script=__file__, seed=0, data=path,
            note=f"retrieval latency vs overdueness within cells, cap {cap} ms")


if __name__ == "__main__":
    if len(sys.argv) < 2: sys.exit(__doc__)
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 60000)
