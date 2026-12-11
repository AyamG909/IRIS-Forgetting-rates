# Forgetting-rate heterogeneity from spaced-repetition logs

Code for my IRIS National Fair 2026 project, "Do Some Flashcards Fade Faster? Late Reviews and Scheduler Selection Bias in Anki Records".

Anki sets each review delay from the card's own learning history, so delay and difficulty are confounded. This project estimates how forgetting rates vary across cards using overdueness: within cells of (user, learning rating sequence, number of learning days) the scheduled interval is fixed, so the remaining variation in delay comes from the user reviewing late.

## Data

- Real data: [open-spaced-repetition/anki-revlogs-10k](https://huggingface.co/datasets/open-spaced-repetition/anki-revlogs-10k). Its licence does not allow redistribution, so no real data is included. `download_subset.py` fetches the same 100 users with a fixed seed, and `data/sampled_users_*.txt` list the files used.
- `sim_v3.csv` is simulated by `sim_end2end.py` with a known truth, in the same format as the real data, so the analysis scripts run on it unchanged.

## Running

Most scripts take the data file as their first argument, e.g. `python3 overdue.py v3.csv` or `python3 overdue.py sim_v3.csv`.

1. Data: `download_subset.py` → `extract_v3.py` (writes `v3.csv`); `extract_nth.py`, `download_decks.py`, `merge_decks.py`
2. Descriptive and threat tests: `diag.py`, `overdue.py`, `ladder_all100.py`, `ladder_leaveout.py`, `ladder_w.py`, `falsify.py`, `deferral.py`, `latency.py`, `mechanism.py`, `deckcontrol.py`
3. Models: `fit_models.py` (pooled), `fit_stratified.py`, `fit_clean.py` and `robust.py` (within-cell estimator), `inference.py`, `userboot.py`, `jackknife.py`, `sensitivity.py`, `nulltest.py`, `placebo.py`, `flex.py`, `fit_big.py`, `fit_big_boot.py`, `check_mixture.py`
4. Known-truth simulation: `sim_end2end.py`, `sim_fit_robust.py`, `attenuation.py`, `arms.py`, `jitter.py`
5. Consequences: `scheduler_cost.py`, `learner_impact.py`
6. FSRS checks: `fsrs_audit.py`, `fsrs_audit_fit.py`, `fsrs_probe.py`, `fsrs_targets.py`, `sim_decay_check_v2.py`
7. Figures: `figures.py`

Requirements: Python 3, pandas, NumPy, SciPy, pyarrow, matplotlib; `fsrs` and `fsrs-rs-python` 0.9.3 for the FSRS scripts.

## Held-out users

`fit_models.split_of` hashes the user field: 49 development users, 51 held out of all model fitting. The held-out run (`robust.py --confirm`) was made once, after the prediction in `preregistration/` was written. One of its four predictions held.

## Outputs

`outputs/` holds the saved output of each logged run. `runlog.jsonl` records each run's script hash, input hash and seed.

## Note

The analysis scripts were written with AI assistance. I designed each step, ran the scripts and checked the outputs. The derivations are my own.
