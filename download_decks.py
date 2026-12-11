"""
Download the CARDS and DECKS tables for the users already sampled.

Why this exists. The dataset card (huggingface.co/datasets/open-spaced-repetition/anki-revlogs-10k)
lists three tables per user:
    revlogs/user_id=*/data.parquet   (what download_subset.py fetched)
    cards/user_id=*/data.parquet     card_id, note_id, deck_id
    decks/user_id=*/data.parquet     deck_id, parent_id, preset_id
download_subset.py keeps only paths containing "revlog", so cards and decks were never downloaded.
That is why the paper says deck IDs "were not downloaded" -- which is accurate. This script fetches
them so the deck / preset confound can actually be tested.

No repo listing is needed (listing is blocked in some environments): the user ids come from the
saved sampled_users_*.txt files, so the paths are built directly. Files land in anki_data/ in the
same layout as the revlogs, and existing files are skipped, so it is safe to re-run.

Run on the machine that is logged in to Hugging Face (the dataset is gated):
    python3 download_decks.py sampled_users_100.txt anki_data
    python3 download_decks.py sampled_users_400disjoint.txt anki_data_500    # later, optional

Then tell Claude it finished. Nothing is analysed here.
"""
import sys, os
from huggingface_hub import hf_hub_download

REPO = "open-spaced-repetition/anki-revlogs-10k"
ids_file, out = sys.argv[1], sys.argv[2]
ids = [l.strip() for l in open(ids_file) if l.strip()]
print(f"{len(ids)} users from {ids_file}  ->  {out}")

ok = skipped = failed = 0
bad = []
for i, uid in enumerate(ids, 1):
    for table in ("cards", "decks"):
        rel = f"{table}/user_id={uid}/data.parquet"
        dest = os.path.join(out, rel)
        if os.path.exists(dest):
            skipped += 1
            continue
        try:
            hf_hub_download(REPO, rel, repo_type="dataset", local_dir=out)
            ok += 1
        except Exception as e:                       # report, never hide
            failed += 1
            bad.append((rel, type(e).__name__))
    if i % 10 == 0:
        print(f"  {i}/{len(ids)} users   downloaded {ok}  skipped {skipped}  failed {failed}", flush=True)

print(f"\ndone.  downloaded {ok}  already present {skipped}  failed {failed}")
for rel, why in bad[:20]:
    print("  FAILED", rel, why)
if failed:
    print("If failures are 401/403: log in with `huggingface-cli login` and accept the dataset's "
          "conditions on its web page, then re-run (it resumes).")
