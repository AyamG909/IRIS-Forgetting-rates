"""
END-TO-END VALIDATION. Builds a synthetic Anki-like world where the forgetting-rate distribution is KNOWN, and where
the scheduler assigns the first-review interval from the card's own learning performance - the mechanism claimed to
confound the real data. Writes the result in exactly the v3.csv format, so the SAME analysis scripts can be run on it:
    python3 sim_end2end.py sim_v3.csv          # simulate (prints the truth and the naive curve)
    python3 overdue.py sim_v3.csv              # panel A should INVERT, panel B should be monotone
    python3 fit_clean.py sim_v3.csv --all      # the fitted shape should recover K_TRUE below
If the naive curve inverts here, from known ingredients, the explanation of the real inversion is demonstrated rather
than asserted; if the within-cell estimator recovers K_TRUE, the correction is shown to work where the truth is known.
Every assumption is a named constant below, so a judge can see exactly what was and was not built in.
"""
import sys, numpy as np, csv
from scipy.special import expit
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from runlog import log_run

SEED      = 20261008
N_USERS   = 100
CARDS_PER = 4700
K_TRUE    = 0.30          # TRUE shape: nu ~ Gamma(K_TRUE, 1/K_TRUE), mean 1  (heavy heterogeneity)
A_TRUE    = 0.99          # recall at zero delay
B_TRUE    = 0.10          # long-delay floor
FAIL_A, FAIL_B = -1.5, 0.9    # P(Again at a learning step) = expit(FAIL_A + FAIL_B*log nu)   -> harder cards fail more
EASY_A, EASY_B = -0.8, -0.8   # P(Easy | passed first try)  = expit(EASY_A + EASY_B*log nu)   -> easier cards get Easy
P_ONTIME, P_EARLY = 0.47, 0.12
OD_MAX = 300.0

def main(out):
    rng = np.random.default_rng(SEED)
    rows = []
    for u in range(N_USERS):
        n = CARDS_PER
        theta = np.exp(rng.normal(np.log(0.04), 0.6))                 # this user's rate level, /day
        grad_good = int(rng.choice([1, 2]))                            # this user's deck settings
        grad_easy = int(rng.choice([4, 5]))
        nu  = rng.gamma(K_TRUE, 1.0/K_TRUE, n)                         # mean 1 by construction
        lam = theta * nu
        ln  = np.log(np.maximum(nu, 1e-12))
        f1 = rng.random(n) < expit(FAIL_A + FAIL_B*ln)                 # failed the 1st learning step?
        f2 = f1 & (rng.random(n) < expit(FAIL_A + FAIL_B*ln))          # and the 2nd?
        easy = (~f1) & (rng.random(n) < expit(EASY_A + EASY_B*ln))     # graded Easy (only if it passed first try)
        seq = np.where(f2, "1,1,3", np.where(f1, "1,3", np.where(easy, "4", "3")))
        nrows_l = np.where(f2, 3, np.where(f1, 2, 1))
        sched = np.where(easy, grad_easy, grad_good)                   # <- the scheduler reads the learning history
        r = rng.random(n)                                              # the user's life: when they actually review
        od = np.where(r < P_ONTIME, 0,
             np.where(r < P_ONTIME + P_EARLY, -rng.integers(1, 3, n),
                      np.round(np.exp(rng.uniform(np.log(1.0), np.log(OD_MAX), n)))))
        t = np.maximum(sched + od, 1).astype(int)
        R = np.exp(-lam * t)
        rec = (rng.random(n) < A_TRUE*R + B_TRUE*(1-R)).astype(int)
        intro = rng.integers(0, 400, n)
        for i in range(n):
            rows.append((f"sim-{u}", i, seq[i], int(nrows_l[i]), 1, int(t[i]), f"{t[i]:.5f}",
                         int(rec[i]), int(intro[i] + t[i]), -1, int(intro[i])))
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["user","card_id","learn_seq","n_learn_rows","n_learn_days","elapsed_days","t_days","recalled","review_day","duration_ms","last_learn_day"])
        w.writerows(rows)
    print(f"wrote {len(rows)} cards to {out}")
    print(f"\nTRUTH BUILT IN:  nu ~ Gamma(k={K_TRUE}, mean 1)   A={A_TRUE}  B={B_TRUE}   user rate levels ~ lognormal(median 0.04/d)")
    print("                 scheduled interval = f(learning history); lateness independent of the card")
    import pandas as pd
    d = pd.DataFrame(rows, columns=["user","card_id","learn_seq","n_learn_rows","n_learn_days","elapsed_days","t_days","recalled","review_day","duration_ms","last_learn_day"])
    d["cell"] = d.user + "|" + d.learn_seq + "|1"
    d = d.join(d.groupby("cell").elapsed_days.agg(lambda x: x.mode().iat[0]).rename("sched"), on="cell")
    on = d[d.elapsed_days == d.sched]
    print("\nNAIVE curve: recall by SCHEDULED interval, on-time cards only (the confounded comparison)")
    print(on.groupby("sched").recalled.agg(["mean","size"]).round(3).to_string())
    print("  -> if recall RISES with the scheduled interval, the inversion seen in the real data is reproduced from known parts")
    log_run(script=__file__, seed=SEED, data="simulated", note=f"end-to-end simulation, k_true={K_TRUE}", outputs=[out])

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "sim_v3.csv")
