
#Download a random subset of Anki revlog parquet files from Hugging Face (gated dataset).

import sys, random, os
from huggingface_hub import list_repo_files, hf_hub_download
REPO = "open-spaced-repetition/anki-revlogs-10k"
out = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 100
files = [f for f in list_repo_files(REPO, repo_type="dataset") if f.endswith(".parquet")]
print(f"{len(files)} parquet files in repo. First 10:"); [print("  ", f) for f in files[:10]]
rev = [f for f in files if "revlog" in f.lower()] or files
print(f"{len(rev)} look like revlog files")
random.seed(20261008)                      # fixed seed so the subset is reproducible
pick = sorted(random.sample(rev, min(n, len(rev))))
os.makedirs(out, exist_ok=True)
for i, f in enumerate(pick, 1):
    hf_hub_download(REPO, f, repo_type="dataset", local_dir=out)
    if i % 10 == 0: print(f"downloaded {i}/{len(pick)}", flush=True)
print("done ->", out)
