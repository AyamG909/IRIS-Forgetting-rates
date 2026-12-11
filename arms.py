"""
IS THERE A FEASIBLE FIX? — what a flashcard app could actually deploy.

jitter.py established the negative half: multiplying the scheduled interval by a random factor
does not recover the memory model, because the confounding is systematic rather than noisy.
An inline run then tried partial randomisation (replacing the scheduled interval outright for
a fraction of cards) and found that too recovers nothing -- but it fitted the pooled model to
ALL cards, so the confounded majority dominated the likelihood. That is a property of the FIT.

This script asks the open question of if the app randomises a small fraction of
intervals and fits the memory model to ONLY those cards, does it recover the truth, and what
does it cost in retention?

Both halves matter to a stakeholder:
  full randomisation  = an experiment. Recovers the truth, costs ~10 points of retention.
  partial + subset fit = a 5% holdout experiment. If it recovers the truth at a small cost,
                         the app has a deployable fix and this project's recommendation
                         becomes "do this", not merely "your current estimates are wrong".

This also RECONSTRUCTS the arms in jitter_arms.csv, which came from an inline run with no
surviving script. The reconstruction is compared against that file at the end; where the two
disagree, THIS script's numbers are the ones to use.

Usage: python3 arms.py <arm>        arm in: baseline jitter08 rand05 rand20 rand100
       python3 arms.py report       print the table from arms_results.json
"""
import sys, os, time, json
import numpy as np, pandas as pd
from scipy import stats
from scipy.optimize import minimize
from scipy.special import expit, logit

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from runlog import log_run

# constants copied verbatim from jitter.py / sim_end2end.py 
SEED = 20261008
N_USERS, CARDS_PER = 100, 4700
K_TRUE, A_TRUE, B_TRUE = 0.30, 0.99, 0.10
FAIL_A, FAIL_B = -1.5, 0.9
EASY_A, EASY_B = -0.8, -0.8
P_ONTIME, P_EARLY = 0.47, 0.12
OD_MAX = 300.0
RAND_LO, RAND_HI = 1.0, 30.0      # randomised interval drawn log-uniform on [1, 30] days
N_SEEDS = 3
OUT = "arms_results.json"

ARMS = {
    "baseline":  dict(jitter=0.0, p_rand=0.00, label="current apps: interval = f(history)"),
    "jitter08":  dict(jitter=0.8, p_rand=0.00, label="jitter sigma 0.8 (very large)"),
    "rand05":    dict(jitter=0.0, p_rand=0.05, label="randomise 5% of cards"),
    "rand20":    dict(jitter=0.0, p_rand=0.20, label="randomise 20% of cards"),
    "rand100":   dict(jitter=0.0, p_rand=1.00, label="randomise 100% (a full experiment)"),
}

#the conventional pooled fit, as in fit_models.py / jitter.py
U = np.linspace(-14, 6, 2400); LAM = np.exp(U)

def Rpool(th, d):
    k, b = np.exp(th[:2])
    lp = stats.gamma.logpdf(LAM, a=k, scale=1/b) + U
    w = np.exp(lp - lp.max()); w /= w.sum()
    return np.exp(-np.outer(d, LAM)) @ w

def nll_pool(th, d, n, s):
    R = Rpool(th, d); A, B = expit(th[2]), expit(th[3])
    p = np.clip(A*R + B*(1-R), 1e-9, 1-1e-9)
    return -(s*np.log(p) + (n-s)*np.log1p(-p)).sum()

def fit_pooled(d):
    """d: DataFrame with columns t, rec. Returns recovered k, A, B."""
    agg = d.groupby("t").rec.agg(["size", "sum"]).reset_index()
    dd = agg.t.values.astype(float)
    n = agg["size"].values.astype(float)
    s = agg["sum"].values.astype(float)
    best = None
    for x0 in ([np.log(0.5), np.log(15)], [np.log(1.5), np.log(50)], [np.log(0.3), np.log(8)]):
        r = minimize(nll_pool, np.r_[x0, logit(0.95), logit(0.2)], args=(dd, n, s),
                     method="Nelder-Mead",
                     options=dict(xatol=1e-4, fatol=1e-6, maxiter=1500, maxfev=1500))
        if best is None or r.fun < best.fun:
            best = r
    return dict(k=float(np.exp(best.x[0])), A=float(expit(best.x[2])),
                B=float(expit(best.x[3])), cards=int(n.sum()), delays=len(dd))


def simulate(jitter, p_rand, seed):
    """jitter.py's world. p_rand = fraction of cards whose interval is REPLACED by a random draw."""
    rng = np.random.default_rng(seed)
    out = []
    for u in range(N_USERS):
        n = CARDS_PER
        theta = np.exp(rng.normal(np.log(0.04), 0.6))
        gg, ge = int(rng.choice([1, 2])), int(rng.choice([4, 5]))
        nu = rng.gamma(K_TRUE, 1.0/K_TRUE, n); lam = theta*nu
        ln = np.log(np.maximum(nu, 1e-12))
        f1 = rng.random(n) < expit(FAIL_A + FAIL_B*ln)
        f2 = f1 & (rng.random(n) < expit(FAIL_A + FAIL_B*ln))
        easy = (~f1) & (rng.random(n) < expit(EASY_A + EASY_B*ln))
        sched = np.where(easy, ge, gg).astype(float)
        if jitter > 0:
            sched = np.maximum(np.round(sched * np.exp(rng.normal(0, jitter, n))), 1)
        # the randomised subset: interval drawn independently of the card, which is the point
        is_rand = rng.random(n) < p_rand
        if p_rand > 0:
            draw = np.round(np.exp(rng.uniform(np.log(RAND_LO), np.log(RAND_HI), n)))
            sched = np.where(is_rand, np.maximum(draw, 1), sched)
        r = rng.random(n)
        od = np.where(r < P_ONTIME, 0,
             np.where(r < P_ONTIME + P_EARLY, -rng.integers(1, 3, n),
                      np.round(np.exp(rng.uniform(np.log(1.0), np.log(OD_MAX), n)))))
        t = np.maximum(sched + od, 1).astype(int)
        R = np.exp(-lam*t)
        rec = (rng.random(n) < A_TRUE*R + B_TRUE*(1-R)).astype(int)
        out.append(pd.DataFrame({"t": t, "rec": rec, "is_rand": is_rand}))
    return pd.concat(out, ignore_index=True)


def run_arm(name):
    cfg = ARMS[name]
    print(f"ARM {name}: {cfg['label']}   jitter={cfg['jitter']}  p_rand={cfg['p_rand']}")
    print(f"true k = {K_TRUE}; {N_SEEDS} seeds\n")
    recs = []
    for i in range(N_SEEDS):
        t0 = time.time()
        d = simulate(cfg["jitter"], cfg["p_rand"], SEED + 1000*i + int(cfg["p_rand"]*97))
        d = d[d.t >= 1]
        ret = float(d.rec.mean())

        all_fit = fit_pooled(d)                       # what the app does today
        sub_fit = None                                # fit on ONLY the randomised cards
        if 0 < cfg["p_rand"] < 1:
            sub = d[d.is_rand]
            if len(sub) > 2000:
                sub_fit = fit_pooled(sub)

        rec = dict(arm=name, label=cfg["label"], seed=i, retention=ret,
                   k_all=all_fit["k"], A_all=all_fit["A"], B_all=all_fit["B"],
                   cards_all=all_fit["cards"],
                   k_sub=(sub_fit["k"] if sub_fit else None),
                   cards_sub=(sub_fit["cards"] if sub_fit else None),
                   secs=round(time.time()-t0, 1))
        recs.append(rec)
        ks = f"{rec['k_sub']:.3f}" if rec["k_sub"] is not None else "   -  "
        print(f"  seed {i}: retention {ret:.4f}   k(all cards) {rec['k_all']:>12.3f}   "
              f"k(randomised subset only) {ks}   [{rec['secs']}s]", flush=True)

    prev = json.load(open(OUT)) if os.path.exists(OUT) else []
    prev = [r for r in prev if r.get("arm") != name] + recs
    json.dump(prev, open(OUT, "w"), indent=1)
    print(f"\nappended {len(recs)} rows to {OUT}")
    log_run(script=__file__, seed=SEED, data="simulated",
            note=f"feasible-fix arms: {name} ({cfg['label']}), k_true={K_TRUE}, "
                 f"pooled fit on all cards vs on randomised subset only",
            outputs=[OUT])


def report():
    rows = json.load(open(OUT))
    d = pd.DataFrame(rows)
    g = d.groupby(["arm", "label"]).agg(
        retention=("retention", "mean"),
        k_all=("k_all", "mean"),
        k_sub=("k_sub", "mean"),
        cards_sub=("cards_sub", "mean"),
        seeds=("seed", "size")).reset_index()
    order = [a for a in ARMS if a in set(g.arm)]
    g = g.set_index("arm").loc[order].reset_index()
    base = g.loc[g.arm == "baseline", "retention"]
    base = float(base.iloc[0]) if len(base) else np.nan

    print(f"TRUE k = {K_TRUE}.  Mean over {int(g.seeds.max())} seeds.")
    print(f"{'arm':<38} {'retention':>10} {'cost pp':>8} {'k (all cards)':>15} "
          f"{'k (rand subset)':>16} {'subset n':>9}")
    for _, r in g.iterrows():
        cost = 100*(base - r.retention) if np.isfinite(base) else np.nan
        ks = f"{r.k_sub:.3f}" if pd.notna(r.k_sub) else "-"
        cn = f"{int(r.cards_sub):,}" if pd.notna(r.cards_sub) else "-"
        print(f"{r.label:<38} {r.retention:>10.4f} {cost:>+8.2f} {r.k_all:>15.3f} "
              f"{ks:>16} {cn:>9}")

    print("\nRead: k near K_TRUE means the truth was recovered; a huge k means the fit sees")
    print("NO heterogeneity at all. 'cost pp' is retention given up against the baseline.")
    print("The question this script exists to answer: does a partial-randomisation arm")
    print("recover the truth when the fit is restricted to the randomised cards?")

    if os.path.exists("jitter_arms.csv"):
        print("\n--- reconstruction check against jitter_arms.csv (inline run, no script) ---")
        old = pd.read_csv("jitter_arms.csv")
        for _, r in g.iterrows():
            m = old[old.arm == r.label]
            if len(m):
                print(f"{r.label:<38} k: {float(m.k_naive.iloc[0]):>12.3f} -> {r.k_all:>12.3f}   "
                      f"retention: {float(m.retention.iloc[0]):.4f} -> {r.retention:.4f}")
        print("Where the two disagree, THIS script's numbers are the ones to use.")


if __name__ == "__main__":
    a = sys.argv[1] if len(sys.argv) > 1 else "report"
    if a == "report":
        report()
    elif a in ARMS:
        run_arm(a)
    else:
        print(f"unknown arm '{a}'. choose from: {' '.join(ARMS)} report")
        sys.exit(1)
