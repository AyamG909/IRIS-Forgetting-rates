"""
EXTRACT THE N-TH REVIEW IN REVIEW STATE, NOT ONLY THE FIRST.

extract_v3.py keeps one row per card: its FIRST review in review state. That makes
"first reviews only" a limitation of every result in this project. This generalises it,
so the same identification design can be run on second reviews, third reviews and so on.

What changes for N > 1. The scheduler sets the N-th interval from everything the card has
done so far, which now includes the earlier REVIEW ratings and intervals, not just the
learning steps. So the conditioning set has to grow with N or the cell no longer holds the
scheduled interval fixed. Columns written for that purpose:
    learn_seq        ratings of the learning steps (as in v3)
    prior_rev_seq    ratings of the review-state reviews BEFORE this one
    prev_interval    the realised delay of the immediately preceding review
A cell for N-th reviews is (user, learn_seq, n_learn_days, prior_rev_seq, prev_interval).

Usage:  python3 extract_nth.py ROOT_DIR OUT.csv N [MAX_USERS]
"""
import sys, glob, os, csv
import numpy as np, pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from runlog import log_run

NEED = ["card_id", "rating", "state", "elapsed_days", "elapsed_seconds"]
COLS = ["user", "card_id", "learn_seq", "n_learn_rows", "n_learn_days", "prior_rev_seq",
        "prev_interval", "review_index", "elapsed_days", "t_days", "recalled",
        "review_day", "duration_ms"]


def process(path, N):
    schema = pq.read_schema(path).names
    if not all(c in schema for c in NEED):
        return None
    cols = NEED + [c for c in ("day_offset", "duration") if c in schema]
    t = pq.read_table(path, columns=cols).to_pandas()
    for c in ("day_offset", "duration"):
        if c not in t.columns:
            t[c] = -1
    t["n_prior"] = t.groupby("card_id", sort=False).cumcount()

    rev = t[(t.state == 2) & (t.elapsed_days >= 0) & (t.elapsed_seconds >= 0)].copy()
    rev["rev_idx"] = rev.groupby("card_id", sort=False).cumcount()      # 0 = first review

    target = rev[rev.rev_idx == N - 1]
    if not len(target):
        return None
    pos = dict(zip(target.card_id, target.n_prior))

    # everything before the target review, split into learning steps and earlier reviews
    pre = t[t.card_id.isin(set(target.card_id))].copy()
    pre = pre[pre.n_prior < pre.card_id.map(pos)]
    learn = pre[pre.state != 2]
    priorrev = pre[pre.state == 2]

    gl = learn.groupby("card_id", sort=False)
    gr = priorrev.groupby("card_id", sort=False)

    o = target[["card_id", "elapsed_days", "elapsed_seconds", "rating",
                "day_offset", "duration", "rev_idx"]].copy()
    o["learn_seq"] = o.card_id.map(gl.rating.apply(lambda r: ",".join(map(str, r)))).fillna("")
    o["n_learn_rows"] = o.card_id.map(gl.size()).fillna(0).astype(int)
    o["n_learn_days"] = o.card_id.map(gl.day_offset.nunique()).fillna(0).astype(int)
    o["prior_rev_seq"] = o.card_id.map(gr.rating.apply(lambda r: ",".join(map(str, r)))).fillna("")
    o["prev_interval"] = o.card_id.map(gr.elapsed_days.last()).fillna(-1).astype(int)
    o["t_days"] = o.elapsed_seconds / 86400.0
    o["recalled"] = (o.rating >= 2).astype(int)
    return o


def main(root, outcsv, N, max_users=None):
    files = sorted(glob.glob(os.path.join(root, "**", "*.parquet"), recursive=True))
    files = [f for f in files if "revlog" in f.lower()] or files
    if max_users:
        files = files[:int(max_users)]
    print(f"{len(files)} files, extracting review #{N}")
    n_cards = n_used = 0
    with open(outcsv, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(COLS)
        for i, p in enumerate(files):
            o = process(p, N)
            if o is None:
                continue
            n_used += 1
            user = os.path.relpath(p, root)
            for r in o.itertuples(index=False):
                w.writerow([user, r.card_id, r.learn_seq, r.n_learn_rows, r.n_learn_days,
                            r.prior_rev_seq, r.prev_interval, r.rev_idx + 1, r.elapsed_days,
                            f"{r.t_days:.5f}", r.recalled, r.day_offset, r.duration])
            n_cards += len(o)
            if (i + 1) % 25 == 0:
                print(f"  {i+1}/{len(files)}  {n_cards:,} cards", flush=True)
    print(f"\nfiles used {n_used}   cards {n_cards:,}   -> {outcsv}")
    log_run(script=__file__, seed=0, data=root,
            note=f"extraction of review #{N}, {n_used} files, {n_cards} cards", outputs=[outcsv])


if __name__ == "__main__":
    if len(sys.argv) < 4: sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]),
         sys.argv[4] if len(sys.argv) > 4 else None)
