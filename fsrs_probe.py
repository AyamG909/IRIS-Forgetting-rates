"""
FSRS PROBE (stage 1) -- can the real FSRS optimizer recover forgetting at delays its own scheduler rarely produced?

BACKUP EXPERIMENT. Not in the submitted paper. Added 30 Oct 2026. Decide later whether it goes in the poster.

THE WORLD (known truth)
  One learner, N cards. Card i has true rate lam_i = THETA * nu_i, nu_i ~ Gamma(shape K_TRUE, mean 1).
  P(recall after t days) = A*exp(-lam*t) + B*(1-exp(-lam*t)).         constants copied from arms.py/jitter.py
  The memory does NOT change with review. So this is the FIRST-REVIEW design of the paper, not FSRS's full world.

THE APP (real FSRS code, default parameters, target retention 0.9)
  1. The learner rates the card at first sight. Harder cards are more likely to get Again/Hard, easier ones
     Easy (same logistic form as arms.py for Again/Easy; the Hard rule is a NEW design choice, flagged).
  2. FSRS's own next_states() gives the interval for that rating (min 1 day). No fuzz.
  3. The learner reviews on time, early or late (distribution copied from arms.py).
  4. Recall is drawn from the TRUE model at the realised delay.  Rating 3 if recalled, 1 if not.

THE FIT
  FSRS optimizer (fsrs-rs-python compute_parameters) on 2-review items: (first rating, 0) -> (r2, delay).
  Because every item has length 2, only the initial stabilities and the decay can be informed; the
  stability-growth weights see nothing. This is deliberate: it isolates selection, not model mismatch.

THE TEST
  A fresh PROBE cohort of cards, same first-rating rule. For cards first rated Good, force the second review
  at delay t in PROBE_T regardless of any scheduler. Empirical recall = truth. Compare with
  (a) FSRS default parameters, (b) FSRS fitted on the scheduler's logs.

READ THE RESULT BOTH WAYS. If the fitted FSRS matches the truth at long delays, the selection problem did not
bite this estimator in this world. That is a finding too.

Usage: python3 fsrs_probe.py [n_cards] [seed]
"""
import sys, os, time, json
from datetime import datetime, timedelta, timezone
import numpy as np, pandas as pd
from scipy.special import expit
import fsrs_rs_python as rs
import fsrs

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from runlog import log_run

N_CARDS = int(sys.argv[1]) if len(sys.argv) > 1 else 40000
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 20261008
THETA, K_TRUE, A_TRUE, B_TRUE = 0.04, 0.30, 0.99, 0.10
FAIL_A, FAIL_B = -1.5, 0.9           # copied from arms.py
EASY_A, EASY_B = -0.8, -0.8          # copied from arms.py
HARD_A, HARD_B = -1.5, 0.8           # NEW: Hard is likelier for harder cards (design choice)
P_ONTIME, P_EARLY, OD_MAX = 0.47, 0.12, 300.0   # copied from arms.py
DESIRED_RETENTION = 0.90
PROBE_T = [1, 2, 3, 5, 7, 14, 30, 60, 90]
RAND_HI = 300.0     # control arm: delays log-uniform on [1, RAND_HI]
N_PROBE = 600000
RATING_NAMES = {1: "Again", 2: "Hard", 3: "Good", 4: "Easy"}


def first_ratings(nu, rng):
    """1 Again, 2 Hard, 3 Good, 4 Easy. Harder card (large nu) -> worse rating."""
    ln = np.log(np.maximum(nu, 1e-12))
    again = rng.random(len(nu)) < expit(FAIL_A + FAIL_B * ln)
    easy = (~again) & (rng.random(len(nu)) < expit(EASY_A + EASY_B * ln))
    hard = (~again) & (~easy) & (rng.random(len(nu)) < expit(HARD_A + HARD_B * ln))
    r = np.full(len(nu), 3)
    r[again], r[easy], r[hard] = 1, 4, 2
    return r


def p_recall(lam, t):
    R = np.exp(-lam * t)
    return A_TRUE * R + B_TRUE * (1 - R)


def main():
    rng = np.random.default_rng(SEED)
    f = rs.FSRS(list(rs.DEFAULT_PARAMETERS))
    ns = f.next_states(None, DESIRED_RETENTION, 0)
    sched = {1: ns.again.interval, 2: ns.hard.interval, 3: ns.good.interval, 4: ns.easy.interval}
    sched_days = {r: max(1, int(round(v))) for r, v in sched.items()}
    print("FSRS default scheduler, first-review intervals (days, raw -> used):")
    for r in (1, 2, 3, 4):
        print(f"   {RATING_NAMES[r]:5s} {sched[r]:8.3f} -> {sched_days[r]}")

    # ---------------- the logged world
    nu = rng.gamma(K_TRUE, 1.0 / K_TRUE, N_CARDS)
    lam = THETA * nu
    r1 = first_ratings(nu, rng)
    s_days = np.array([sched_days[x] for x in r1])
    u = rng.random(N_CARDS)
    od = np.where(u < P_ONTIME, 0,
         np.where(u < P_ONTIME + P_EARLY, -rng.integers(1, 3, N_CARDS),
                  np.round(np.exp(rng.uniform(np.log(1.0), np.log(OD_MAX), N_CARDS)))))
    t = np.maximum(s_days + od, 1).astype(int)
    rec = rng.random(N_CARDS) < p_recall(lam, t)
    r2 = np.where(rec, 3, 1)
    log = pd.DataFrame(dict(r1=r1, t=t, rec=rec.astype(int), r2=r2, sched=s_days, od=od))
    print(f"\nlogged cards {N_CARDS}; recall {log.rec.mean():.4f}; on time {np.mean(od == 0):.3f}")
    print("first rating shares:", {RATING_NAMES[k]: round(float(v), 3) for k, v in log.r1.value_counts(normalize=True).sort_index().items()})
    print("distinct delays per first rating (variation available to the fit):")
    print(log.groupby("r1").t.agg(["nunique", "median"]).rename(index=RATING_NAMES).to_string())

    # ---------------- fit FSRS optimizer
    idx = rng.permutation(N_CARDS); cut = int(0.8 * N_CARDS)
    tr, te = log.iloc[idx[:cut]], log.iloc[idx[cut:]]
    mk = lambda d: [rs.FSRSItem([rs.FSRSReview(int(a), 0), rs.FSRSReview(int(b), int(c))])
                    for a, b, c in zip(d.r1, d.r2, d.t)]
    items_tr, items_te = mk(tr), mk(te)
    t0 = time.time()
    w = f.compute_parameters(items_tr)
    print(f"\nFSRS optimizer fitted on {len(items_tr)} two-review items in {time.time()-t0:.1f}s")
    wd = list(rs.DEFAULT_PARAMETERS)
    print("  w0-w3 (initial stability by rating) default:", [round(x, 3) for x in wd[:4]])
    print("  w0-w3 fitted                               :", [round(x, 3) for x in w[:4]])
    print(f"  w20 (decay)  default {wd[20]:.4f}   fitted {w[20]:.4f}")
    ev_d = rs.FSRS(wd).evaluate(items_te); ev_f = rs.FSRS(list(w)).evaluate(items_te)
    print(f"  held-out LOGGED outcomes: log-loss default {ev_d.log_loss:.4f}  fitted {ev_f.log_loss:.4f}")

    # ---------------- CONTROL: same optimizer, same population, delays chosen AT RANDOM (log-uniform 1..RAND_HI)
    # If errors at long delays persist here, they come from the curve shape FSRS is forced to use, not from
    # the scheduler choosing the delays. The difference between the two fits is the selection effect.
    nu_c = rng.gamma(K_TRUE, 1.0 / K_TRUE, N_CARDS)
    r1_c = first_ratings(nu_c, rng)
    t_c = np.round(np.exp(rng.uniform(np.log(1.0), np.log(RAND_HI), N_CARDS))).astype(int)
    rec_c = rng.random(N_CARDS) < p_recall(THETA * nu_c, t_c)
    items_c = [rs.FSRSItem([rs.FSRSReview(int(a), 0), rs.FSRSReview(3 if b else 1, int(c))])
               for a, b, c in zip(r1_c, rec_c, t_c)]
    w_c = f.compute_parameters(items_c)
    print(f"\nCONTROL fit (random delays, {len(items_c)} items): w0-w3 {[round(x, 3) for x in w_c[:4]]}  w20 {w_c[20]:.4f}")

    # ---------------- the probe: forced delays on a fresh cohort
    nu_p = rng.gamma(K_TRUE, 1.0 / K_TRUE, N_PROBE)
    lam_p = THETA * nu_p
    r1_p = first_ratings(nu_p, rng)
    out = []
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    for rating in (3, 4, 2):
        m = r1_p == rating
        lam_g = lam_p[m]
        row_state = {}
        for name, params in (("default", wd), ("fitted", list(w)), ("ctrl_rand", list(w_c))):
            fo = rs.FSRS(params)
            mem = fo.memory_state(rs.FSRSItem([rs.FSRSReview(rating, 0)]))
            sch = fsrs.Scheduler(parameters=tuple(params), desired_retention=DESIRED_RETENTION, enable_fuzzing=False)
            row_state[name] = (mem, sch)
        for tt in PROBE_T:
            truth = float(np.mean(rng.random(lam_g.size) < p_recall(lam_g, tt)))
            rowd = dict(first_rating=RATING_NAMES[rating], delay=tt, n=int(lam_g.size), truth=truth)
            for name, (mem, sch) in row_state.items():
                card = fsrs.Card(stability=mem.stability, difficulty=mem.difficulty,
                                 state=fsrs.State.Review, last_review=now, due=now)
                rowd[name] = float(sch.get_card_retrievability(card, now + timedelta(days=tt)))
            out.append(rowd)
    P = pd.DataFrame(out)
    P["err_default"] = P["default"] - P.truth
    P["err_fitted"] = P["fitted"] - P.truth
    P["err_ctrl"] = P["ctrl_rand"] - P.truth
    pd.set_option("display.width", 200)
    print("\nPROBE: recall at a FORCED delay (truth) vs FSRS prediction, fresh cards, by first rating")
    print(P.round(4).to_string(index=False))
    print("\nlogged (scheduler-chosen) delays for reference -- median by first rating:",
          log.groupby("r1").t.median().rename(index=RATING_NAMES).to_dict())
    P.to_csv("fsrs_probe_results.csv", index=False)
    json.dump(dict(w_default=wd, w_fitted=list(map(float, w)), w_ctrl=list(map(float, w_c)),
                   n_cards=N_CARDS, seed=SEED),
              open("fsrs_probe_params.json", "w"))
    log_run(script=__file__, seed=SEED, data="simulated",
            note=f"FSRS probe stage 1: real FSRS optimizer vs known truth at forced delays; n={N_CARDS}",
            outputs=["fsrs_probe_results.csv", "fsrs_probe_params.json"])


if __name__ == "__main__":
    main()
