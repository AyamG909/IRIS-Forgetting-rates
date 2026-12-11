"""
DECK / PRESET CONTROL.   (30 Oct 2026)    Pre-registered: PREDICTION_deck_control_2026-10-30.txt

Question: does the overdueness result survive when cells are ALSO split by the deck (or the scheduler preset)
the card lives in? A deck can carry its own scheduler preset, and a user can neglect a whole deck, either of
which could tie lateness to card type.

Arms, all on MATCHED cards only (cards that have a row in the cards table; 73.7% of v3.csv), so any difference
between arms is the control and not the loss of unmatched cards:
    A  cell = user | learning history | learning days                (the original definition)
    B  cell = A | preset_id
    C  cell = A | deck_id
Plus ORIG = the original definition on ALL cards, used only to VALIDATE the ladder implementation against the
documented Panel B (+0.9, 0, -1.7, -4.3, -8.0, -12.3, -13.3, -24.6 pp).

LADDER (descriptive, all 100 users): recall change vs the same cell's on-time recall, by overdueness bin.
   cells need >= 30 cards and >= 3 distinct delays; scheduled interval = modal realised delay in the cell.
FITS (development users only, 49): robust.py's within-cell fit, ALL overdueness; Gamma k, heterogeneity gain.
The 51 held-out users are NOT used.

Usage: python3 deckcontrol.py ladder v3_deck.csv
       python3 deckcontrol.py fit    v3_deck.csv  A|B|C
"""
import sys, os
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import robust as R
from fit_models import split_of
from runlog import log_run

BINS = [-100000, -1, 0, 1, 3, 7, 14, 30, 100000]
LABELS = ["early", "on time", "1", "2-3", "4-7", "8-14", "15-30", "31+"]
DOC = [0.9, 0.0, -1.7, -4.3, -8.0, -12.3, -13.3, -24.6]      # documented Panel B, 100 users, original cells


def load(path):
    df = pd.read_csv(path, dtype={"learn_seq": str}).fillna({"learn_seq": ""})
    df = df[df.elapsed_days >= 1].copy()
    return df


def with_cells(df, arm):
    d = df.copy()
    if arm == "ORIG":
        pass
    else:
        d = d[d.deck_id.notna()].copy()
        if arm == "B":
            d["learn_seq"] = d.learn_seq + "|P" + d.preset_id.astype(int).astype(str)
        elif arm == "C":
            d["learn_seq"] = d.learn_seq + "|D" + d.deck_id.astype(int).astype(str)
        elif arm != "A":
            raise SystemExit("arm must be A, B, C or ORIG")
    return d


def ladder(d, name):
    d = d.copy()
    d["cell"] = d.user + "|" + d.learn_seq + "|" + d.n_learn_days.astype(str)
    g = d.groupby("cell").agg(n=("recalled", "size"), nd=("elapsed_days", "nunique"))
    ok = g[(g.n >= R.MIN_CARDS) & (g.nd >= R.MIN_DELAYS)].index
    d = d[d.cell.isin(ok)].copy()
    d["sched"] = d.groupby("cell").elapsed_days.transform(lambda x: x.mode().iat[0])
    d["od"] = d.elapsed_days - d.sched
    ont = d[d.od == 0].groupby("cell").recalled.mean().rename("ont")
    d = d.join(ont, on="cell")
    d = d[d.ont.notna()]
    d["bin"] = pd.cut(d.od, BINS, labels=LABELS)
    d["chg"] = d.recalled - d.ont
    r = d.groupby("bin", observed=True).agg(change_pp=("chg", lambda x: 100 * x.mean()), cards=("chg", "size"))
    after = r.change_pp.loc["on time":].values
    mono = bool(np.all(np.diff(after) < 0))
    print(f"\n=== LADDER {name}: usable cells {len(ok)}, cards {len(d)}, users {d.user.nunique()} ===")
    print(r.round(2).T.to_string())
    print(f"monotone from 'on time' onward (each bin lower than the previous): {mono}")
    return r, mono


def main():
    mode, path = sys.argv[1], sys.argv[2]
    df = load(path)
    if mode == "ladder":
        r0, _ = ladder(with_cells(df, "ORIG"), "ORIG (all cards, original cells)")
        diff = np.round(r0.change_pp.values - np.array(DOC), 2)
        print("difference from documented Panel B (pp):", diff.tolist(),
              "<- validation: should be ~0 if this implementation matches overdue.py")
        for arm in ("A", "B", "C"):
            ladder(with_cells(df, arm), f"arm {arm} (matched cards)")
        log_run(script=__file__, seed=0, data=path, note="deck control: ladder, all 100 users", outputs=[])
    elif mode == "fit":
        arm = sys.argv[3]
        d = with_cells(df, arm)
        d = d[d.user.map(split_of) == "dev"]
        print(f"ARM {arm}  dev users {d.user.nunique()}  cards {len(d)}")
        a = R.prep(d)
        R.run(a, f"arm {arm}: ALL overdueness (matched cards, dev users)")
        log_run(script=__file__, seed=R.SEED, data=path, note=f"deck control: within-cell fit arm {arm}, dev users", outputs=[])


if __name__ == "__main__":
    main()
