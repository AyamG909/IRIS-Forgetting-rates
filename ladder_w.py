"""
LADDER, overdue.py WEIGHTING.  (30 Oct 2026)  Validation companion to deckcontrol.py. Added AFTER the deck-control run.
deckcontrol.py averages the change over cards. overdue.py (Panel B) averages each cell's change weighted by
min(cards in bin, on-time cards in cell). This script uses the overdue.py weighting on the same arms, so the
ORIG row can be checked against the documented Panel B. It does not replace the pre-registered ladder.
Usage: python3 ladder_w.py v3_deck.csv
"""
import sys, os
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import deckcontrol as D
import robust as R
from runlog import log_run

def ladder_w(d, name):
    d = d.copy()
    d["cell"] = d.user + "|" + d.learn_seq + "|" + d.n_learn_days.astype(str)
    cs = d.groupby("cell").agg(n=("recalled","size"), nd=("elapsed_days","nunique"))
    ok = cs[(cs.n >= 30) & (cs.nd >= 3)].index
    d["sched"] = d.groupby("cell").elapsed_days.transform(lambda x: x.mode().iat[0])
    d["od"] = d.elapsed_days - d.sched
    d = d[d.cell.isin(ok)].copy()
    d["ob"] = pd.cut(d.od, D.BINS, labels=D.LABELS)
    base = d[d.od == 0].groupby("cell").recalled.agg(["mean","size"]).rename(columns={"mean":"p0","size":"n0"})
    g = d.groupby(["cell","ob"], observed=True).recalled.agg(["mean","size"]).reset_index().join(base, on="cell").dropna()
    g["w"] = np.minimum(g["size"], g.n0)
    out = {}
    for b, gg in g.groupby("ob", observed=True):
        if gg.w.sum() == 0: continue
        out[b] = 100 * np.average(gg["mean"] - gg.p0, weights=gg.w)
    s = pd.Series(out).reindex(D.LABELS)
    mono = bool(np.all(np.diff(s.loc["on time":].values) < 0))
    print(f"\n=== LADDER (overdue.py weighting) {name}: usable cells {len(ok)} ===")
    print(s.round(2).to_frame().T.to_string())
    print("monotone from 'on time' onward:", mono)
    return s

df = D.load(sys.argv[1])
s0 = ladder_w(D.with_cells(df, "ORIG"), "ORIG")
print("difference from documented Panel B (pp):", np.round(s0.values - np.array(D.DOC), 2).tolist())
for arm in ("A","B","C"):
    ladder_w(D.with_cells(df, arm), f"arm {arm}")
log_run(script=__file__, seed=0, data=sys.argv[1], note="deck control: ladder with overdue.py weighting (validation)", outputs=[])
