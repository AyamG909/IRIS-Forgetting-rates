"""
FSRS TARGETS -- what retention does a learner actually get when FSRS aims for a target?   (BACKUP, 30 Oct 2026)

Uses the parameters saved by fsrs_probe.py (default FSRS, FSRS fitted on scheduler-chosen logs, FSRS fitted on
random-delay logs) in the SAME known-truth world (true Gamma k = 0.30, memory does not change with review).

For each first rating and each target retention:
  interval_FSRS  = the delay at which FSRS's fitted model predicts the target     (what the app would schedule)
  delivered      = TRUE recall of such a card at that delay                        (what the learner gets)
  interval_TRUE  = the delay at which the TRUE recall equals the target            (what the app should have chosen)
  ratio          = interval_FSRS / interval_TRUE      >1 means the app waits too long

Learning-impact reading: 'shortfall' = target - delivered, in retention points; 'ratio' is the over-waiting factor.
Scope: first review -> second review only. Not FSRS's full multi-review world. Intervals are whole days (>= 1).

Usage: python3 fsrs_targets.py [fsrs_probe_params.json]
"""
import sys, os, json
import numpy as np, pandas as pd
import fsrs_rs_python as rs

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from runlog import log_run
import fsrs_probe as FP        # reuses the world's constants and first_ratings(); main() is not run on import

path = sys.argv[1] if len(sys.argv) > 1 else "fsrs_probe_params.json"
P = json.load(open(path))
TARGETS = [0.90, 0.80, 0.70, 0.60]
RATINGS = {3: "Good", 4: "Easy", 2: "Hard"}
TMAX = 365
N = 600000
rng = np.random.default_rng(FP.SEED + 1)

nu = rng.gamma(FP.K_TRUE, 1.0 / FP.K_TRUE, N)
r1 = FP.first_ratings(nu, rng)
fits = {"default": P["w_default"], "fitted (scheduler logs)": P["w_fitted"], "fitted (random-delay log)": P["w_ctrl"]}

rows = []
for rating, rname in RATINGS.items():
    lam = FP.THETA * nu[r1 == rating]
    # exact expected recall by integer day for this cohort (average over cards of the true model)
    truth_by_day = np.array([FP.p_recall(lam, t).mean() for t in range(0, TMAX + 1)])
    for target in TARGETS:
        ok = np.where(truth_by_day[1:] >= target)[0]
        t_true = int(ok.max()) + 1 if len(ok) else 1       # longest whole-day delay still at/above the target
        for fname, w in fits.items():
            f = rs.FSRS(list(w))
            S = f.memory_state(rs.FSRSItem([rs.FSRSReview(rating, 0)])).stability
            ivl = f.next_interval(S, target, rating)
            t_f = int(min(max(1, round(ivl)), TMAX))
            delivered = float(truth_by_day[t_f])
            rows.append(dict(first_rating=rname, target=target, model=fname, interval_fsrs=t_f,
                             interval_true=t_true, ratio=t_f / t_true, delivered=delivered,
                             shortfall_pp=100 * (target - delivered)))

D = pd.DataFrame(rows)
pd.set_option("display.width", 200)
print("Known-truth world, true Gamma k = 0.30. Whole-day intervals. shortfall_pp > 0 = learner retains LESS than aimed for.\n")
for rname in ("Good", "Hard", "Easy"):
    print(f"--- first rated {rname}")
    print(D[D.first_rating == rname].drop(columns="first_rating").round(3).to_string(index=False))
    print()
D.to_csv("fsrs_targets_results.csv", index=False)
log_run(script=__file__, seed=FP.SEED + 1, data="simulated",
        note="FSRS targets: delivered vs aimed-for retention in known-truth world; reuses fsrs_probe_params.json",
        outputs=["fsrs_targets_results.csv"])
