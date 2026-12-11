"""
FALSIFICATION TEST for the overdueness design. Threat: people are late because they were busy/away, then clear a backlog in
one sitting - and a backlog day might be bad for recall for its own reasons (rushing, fatigue). If so, part of the overdueness
effect is a day effect, not forgetting.
Test: look ONLY at cards reviewed ON TIME (overdue==0). Their delay is exactly as scheduled, so forgetting is held fixed.
Ask whether their recall falls on days with a heavy load / on days when the user was clearing other overdue cards.
  no effect  -> the day-effect story fails, overdueness is clean.
  effect     -> it is real and must be subtracted; the size here is the size of the correction needed.
Also checks time-per-card, since rushing would show up there.
Usage: python3 falsify.py v3.csv
"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from runlog import log_run

df = pd.read_csv(sys.argv[1], dtype={"learn_seq": str}).fillna({"learn_seq": ""})
df = df[(df.elapsed_days >= 1) & (df.review_day >= 0)].copy()
df["cell"] = df.user + "|" + df.learn_seq + "|" + df.n_learn_days.astype(str)
df = df.join(df.groupby("cell").elapsed_days.agg(lambda x: x.mode().iat[0]).rename("sched"), on="cell")
df["overdue"] = df.elapsed_days - df.sched

# day-level measures (computed over ALL first-review cards that user saw that day)
day = df.groupby(["user", "review_day"]).agg(load=("card_id", "size"), od_sum=("overdue", "sum")).reset_index()
df = df.merge(day, on=["user", "review_day"], how="left")
df["others_od"] = (df.od_sum - df.overdue) / np.maximum(df.load - 1, 1)     # mean overdueness of the OTHER cards that day

on = df[df.overdue == 0].copy()
cs = on.groupby("cell").recalled.agg(["size", "mean"])
ok = cs[cs["size"] >= 30].index
on = on[on.cell.isin(ok)].join(cs["mean"].rename("cellmean"), on="cell")
on["dev"] = on.recalled - on.cellmean
print(f"on-time cards in cells with >=30 on-time cards: {len(on)}  cells {on.cell.nunique()}")

def show(col, bins, label):
    b = pd.cut(on[col], bins)
    t = on.groupby(b, observed=True).agg(**{"recall vs cell mean": ("dev", "mean"), "cards": ("dev", "size")})
    print(f"\nON-TIME cards only -- {label}"); print(t.round(4).to_string())

show("load", [0,5,10,20,40,80,160,100000], "by that day's review load (cards reviewed)")
show("others_od", [-1000,0,1,3,7,14,100000], "by how overdue the OTHER cards reviewed that day were")

d = df[(df.duration_ms > 0) & (df.duration_ms < 120000)]
if len(d):
    print("\nTime per card (median ms) by day load -- rushing check")
    print(d.groupby(pd.cut(d.load, [0,5,10,20,40,80,160,100000]), observed=True).duration_ms.agg(["median","size"]).round(0).to_string())
log_run(script=__file__, seed=0, data=sys.argv[1], note="falsification: day/backlog effect on on-time cards")
