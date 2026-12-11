"""
The identification check. Cell = (user, learning rating sequence, number of learning days): inside a cell the scheduler's
SCHEDULED interval is ~fixed, so realised delay varies only because the user reviewed late (overdueness).
Compares two things:
  (A) recall vs the SCHEDULED interval across cells  -> the confounded comparison (what a naive forgetting curve uses)
  (B) recall vs OVERDUENESS within a cell            -> scheduled interval and card difficulty held fixed
If (B) declines cleanly while (A) does not, the flat/non-monotonic pooled curve is a selection artefact, not forgetting.
Usage: python3 overdue.py v2.csv
"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from runlog import log_run

df = pd.read_csv(sys.argv[1], dtype={"learn_seq": str}).fillna({"learn_seq": ""})
df = df[df.elapsed_days >= 1].copy()
df["cell"] = df.user + "|" + df.learn_seq + "|" + df.n_learn_days.astype(str)
mode = df.groupby("cell").elapsed_days.agg(lambda x: x.mode().iat[0]).rename("sched")
df = df.join(mode, on="cell"); df["overdue"] = df.elapsed_days - df.sched

cs = df.groupby("cell").agg(n=("recalled", "size"), nd=("elapsed_days", "nunique"))
ok = cs[(cs.n >= 30) & (cs.nd >= 3)].index
print(f"cards {len(df)}  cells {len(cs)}   usable cells (>=30 cards, >=3 delays): {len(ok)}  holding {int(cs.loc[ok].n.sum())} cards")
print(f"share of cards reviewed on time (overdue==0): {(df.overdue==0).mean():.3f}   late (>0): {(df.overdue>0).mean():.3f}   early (<0): {(df.overdue<0).mean():.3f}")

print("\n(A) CONFOUNDED: recall vs SCHEDULED interval (on-time cards only, across cells)")
on = df[df.overdue == 0]
print(on.groupby(pd.cut(on.sched, [0,1,2,3,5,8,15,30,60,120,100000]), observed=True).recalled.agg(['mean','count']).round(3).to_string())

print("\n(B) CLEAN: recall vs OVERDUENESS, within cell (each cell's own on-time recall subtracted)")
d = df[df.cell.isin(ok)].copy()
d["ob"] = pd.cut(d.overdue, [-100000,-1,0,1,3,7,14,30,100000], labels=["early","on time","1","2-3","4-7","8-14","15-30","31+"])
base = d[d.overdue == 0].groupby("cell").recalled.agg(['mean','size']).rename(columns={'mean':'p0','size':'n0'})
g = d.groupby(["cell","ob"], observed=True).recalled.agg(['mean','size']).reset_index().join(base, on="cell").dropna()
g["w"] = np.minimum(g["size"], g.n0)
rows = []
for b, gg in g.groupby("ob", observed=True):
    if gg.w.sum() == 0: continue
    rows.append((b, np.average(gg["mean"] - gg.p0, weights=gg.w), int(gg["size"].sum()), gg.cell.nunique()))
print(pd.DataFrame(rows, columns=["overdue (days)","recall change vs on-time (same cell)","cards","cells"]).round(4).to_string(index=False))
log_run(script=__file__, seed=0, data=sys.argv[1], note="overdueness identification check")
