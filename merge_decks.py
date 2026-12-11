"""
MERGE DECK / PRESET INFORMATION ONTO v3.csv.   (30 Oct 2026)  -- NO OUTCOME ANALYSIS HERE, coverage only.

v3.csv has one row per first-review card with columns user (parquet path string), card_id, learn_seq, ...
The dataset's other tables (downloaded by download_decks.py):
    cards/user_id=*/data.parquet : card_id, note_id, deck_id
    decks/user_id=*/data.parquet : deck_id, parent_id, preset_id
This joins card_id -> deck_id -> preset_id (per user) and writes v3_deck.csv.
It prints only COVERAGE and STRUCTURE: how many cards matched, decks and presets per user, and how many of
the project's existing cells contain more than one deck or preset. It does not look at recall.

Usage: python3 merge_decks.py v3.csv anki_data v3_deck.csv
"""
import sys, glob, re, os
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from runlog import log_run

src, root, out = sys.argv[1], sys.argv[2], sys.argv[3]
v3 = pd.read_csv(src, dtype={"learn_seq": str}).fillna({"learn_seq": ""})
print("sample of the 'user' field:", v3.user.iloc[0])
v3["user_id"] = v3.user.str.extract(r"user_id=(\d+)")[0].astype("Int64")
assert v3.user_id.notna().all(), "could not read user_id from the user field"
print(f"v3 rows {len(v3)}   users {v3.user_id.nunique()}")


def load(table):
    parts = []
    for f in sorted(glob.glob(f"{root}/{table}/user_id=*/data.parquet")):
        uid = int(re.search(r"user_id=(\d+)", f).group(1))
        d = pd.read_parquet(f); d["user_id"] = uid; parts.append(d)
    return pd.concat(parts, ignore_index=True)


cards, decks = load("cards"), load("decks")
print(f"cards table rows {len(cards)} users {cards.user_id.nunique()}   decks table rows {len(decks)} users {decks.user_id.nunique()}")
cd = cards.merge(decks[["user_id", "deck_id", "parent_id", "preset_id"]], on=["user_id", "deck_id"], how="left")
print(f"cards whose deck_id has a row in the decks table: {cd.preset_id.notna().mean():.4f}")

m = v3.merge(cd[["user_id", "card_id", "deck_id", "parent_id", "preset_id"]], on=["user_id", "card_id"], how="left")
assert len(m) == len(v3), "join changed the row count"
print(f"\nv3 cards matched to a card row : {m.deck_id.notna().mean():.4f}   ({int(m.deck_id.isna().sum())} unmatched)")
print(f"v3 cards matched to a preset   : {m.preset_id.notna().mean():.4f}")

g = m.groupby("user_id").agg(decks=("deck_id", "nunique"), presets=("preset_id", "nunique"))
print("\ndecks per user   (among v3 cards):", g.decks.describe()[["min", "25%", "50%", "75%", "max"]].round(1).to_dict())
print("presets per user (among v3 cards):", g.presets.describe()[["min", "25%", "50%", "75%", "max"]].round(1).to_dict())
print(f"users with more than one deck: {(g.decks > 1).mean():.1%}   more than one preset: {(g.presets > 1).mean():.1%}")

m["cell"] = m.user + "|" + m.learn_seq + "|" + m.n_learn_days.astype(str)
c = m[m.elapsed_days >= 1].groupby("cell").agg(n=("card_id", "size"), decks=("deck_id", "nunique"), presets=("preset_id", "nunique"))
print(f"\nexisting cells (before any size filter): {len(c)}")
print(f"  cells containing more than one deck   : {(c.decks > 1).mean():.1%}")
print(f"  cells containing more than one preset : {(c.presets > 1).mean():.1%}")
big = c[c.n >= 30]
print(f"cells with >= 30 cards: {len(big)};  of those, >1 deck {(big.decks > 1).mean():.1%}, >1 preset {(big.presets > 1).mean():.1%}")

m.drop(columns=["user_id"]).to_csv(out, index=False)
print(f"\nwrote {out}")
log_run(script=__file__, seed=0, data=src,
        note="merge deck_id/preset_id onto v3.csv; coverage and structure only, no outcome analysis",
        outputs=[out])
