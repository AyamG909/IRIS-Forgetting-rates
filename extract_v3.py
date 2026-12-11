"""
Extraction with everything the identification analysis needs. Adds to v2: the DAY of the first review, the time spent on it,
and the last learning day - so we can test the main threat to the overdueness design (that people are late because they were
busy, and busy days are bad for recall for other reasons) using day-level review load.
Output: user, card_id, learn_seq, n_learn_rows, n_learn_days, elapsed_days, t_days, recalled, review_day, duration_ms, last_learn_day
Usage:  python3 extract_v3.py ROOT_DIR OUT.csv [MAX_USERS]
"""
import sys, glob, os, csv
import numpy as np, pyarrow.parquet as pq
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from runlog import log_run

NEED = ["card_id", "rating", "state", "elapsed_days", "elapsed_seconds"]

def find_files(root):
    files = sorted(glob.glob(os.path.join(root, "**", "*.parquet"), recursive=True))
    rev = [f for f in files if "revlog" in f.lower()]
    return rev if rev else files

def process(path):
    schema = pq.read_schema(path).names
    if not all(c in schema for c in NEED): return None
    cols = NEED + [c for c in ("day_offset", "duration") if c in schema]
    t = pq.read_table(path, columns=cols).to_pandas()
    for c in ("day_offset", "duration"):
        if c not in t.columns: t[c] = -1
    t["n_prior"] = t.groupby("card_id", sort=False).cumcount()
    rev = t[(t["state"] == 2) & (t["elapsed_days"] >= 0) & (t["elapsed_seconds"] >= 0)]
    first = rev.groupby("card_id", sort=False).head(1)
    firstrow = dict(zip(first["card_id"], first["n_prior"]))
    pre = t[t["card_id"].isin(set(first["card_id"]))]
    pre = pre[pre["n_prior"] < pre["card_id"].map(firstrow)]
    gp = pre.groupby("card_id", sort=False)
    seq = gp["rating"].apply(lambda r: ",".join(map(str, r)))
    ndays, nrows, lastday = gp["day_offset"].nunique(), gp.size(), gp["day_offset"].max()
    o = first[["card_id", "elapsed_days", "elapsed_seconds", "rating", "day_offset", "duration"]].copy()
    o["learn_seq"] = o.card_id.map(seq).fillna("")
    o["n_learn_rows"] = o.card_id.map(nrows).fillna(0).astype(int)
    o["n_learn_days"] = o.card_id.map(ndays).fillna(0).astype(int)
    o["last_learn_day"] = o.card_id.map(lastday).fillna(-1).astype(int)
    o["t_days"] = o.elapsed_seconds / 86400.0
    o["recalled"] = (o.rating >= 2).astype(int)
    return o

def main(root, outcsv, max_users=None):
    files = find_files(root)
    if max_users: files = files[: int(max_users)]
    print(f"{len(files)} parquet files to process")
    n_cards, n_used = 0, 0
    with open(outcsv, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["user","card_id","learn_seq","n_learn_rows","n_learn_days","elapsed_days","t_days","recalled","review_day","duration_ms","last_learn_day"])
        for i, p in enumerate(files):
            o = process(p)
            if o is None: print("skip (missing columns):", p); continue
            user = os.path.relpath(p, root); n_used += 1
            for r in o.itertuples(index=False):
                w.writerow([user, r.card_id, r.learn_seq, r.n_learn_rows, r.n_learn_days, r.elapsed_days,
                            f"{r.t_days:.5f}", r.recalled, r.day_offset, r.duration, r.last_learn_day])
            n_cards += len(o)
            if (i + 1) % 20 == 0: print(f"  {i+1}/{len(files)} files, {n_cards} cards", flush=True)
    print(f"\nfiles used: {n_used}   cards: {n_cards}   -> {outcsv}")
    log_run(script=__file__, note=f"v3 extraction, {n_used} files, {n_cards} cards", outputs=[outcsv])

if __name__ == "__main__":
    if len(sys.argv) < 3: sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
