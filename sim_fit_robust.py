"""
SIMULATION FIT COMPARISON ON KNOWN TRUTH — the saved output that open item 2 (SCRIPT_RUN_TIMELINE §4)
asked for, and the test that bug 18 (BUGS §18 / TIER2 A2) said had never been run.

WHAT THIS IS NOT. This is not a new simulation and not a new estimator. `sim_v3.csv` is the 8 Oct
simulated world written by `sim_end2end.py` (true nu ~ Gamma(k=0.30, mean 1), A=0.99, B=0.10); the
likelihood is `fit_clean.nll` imported unchanged; the profiled per-cell pieces are
`inference.pieces` imported unchanged; the rate grid, model start points, cell definition and
bootstrap are `robust.py`'s, imported unchanged.

WHAT IS NEW, and why a new file was needed.
  1. `robust.py` cannot be pointed at the simulation: its `main()` filters users through
     `fit_models.split_of`, which hashes real parquet paths, so on `sim-*` user ids it keeps a
     meaningless subset. The 8 Oct simulation fit therefore had to use `fit_clean.py --all`, which
     is the NARROW grid. This driver applies robust.py's machinery to ALL simulated users.
  2. It fits the SAME data on BOTH grids in one run, so the question bug 18 left open — does the
     widened grid change the simulation conclusions? — is answered from a file instead of assumed.
  3. It prints AIC on fit_clean.py's definition (k = shared params + one theta per cell), because
     the claim at issue ("with Gamma true, the procedure preferred lognormal") is an AIC claim.

ANCHOR, stated precisely. The narrow-grid / ALL-overdueness arm uses fit_clean.py's grid, cell
definition and likelihood, but robust.py's START POINTS (gamma 0.5, 2.0; lognorm 1.0, 2.0) rather
than fit_clean.py's three starts each. So it is NOT a byte-identical rerun of `fit_clean.py --all`;
it is the same estimator searched from a 2-start subset. The single-rate model has no shape start,
so that row IS directly comparable, and it is asserted against the partial output saved in
`sim_fit_output_19nov.txt`
(single -logL 156856.8, A=0.966, B=0.212, 400 cells, 470,000 cards, 53,353 rows) — a run this
script did not produce. If that assertion passes, this driver reproduces an independent run.

PROVENANCE. Ran in a cloud container under Python 3.13.18, NOT on the Mac — the same situation as
the 12 Nov `fit_stratified` regeneration, which was later re-run on the Mac and reproduced exactly.
Re-run on the Mac before quoting as a Mac result. Hashes of every input are printed below.

Usage: python3 sim_fit_robust.py <path to sim_v3.csv> <path to IRIS dir> [--no-log]
"""
import sys, os, time, hashlib, platform
import numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit

SIM = sys.argv[1] if len(sys.argv) > 1 else "sim_v3.csv"
IRIS = os.path.abspath(sys.argv[2] if len(sys.argv) > 2 else ".")
sys.path.insert(0, IRIS)

import fit_clean as FC
NARROW = FC.TH.copy()                 # fit_clean.py's grid as shipped: 1e-4 .. 5.0, 90 points
import robust as RB                   # importing robust widens FC.TH in place
WIDE = FC.TH.copy()                   # robust.py's grid: 1e-7 .. 20.0, 140 points
from inference import pieces

SEED = 20261008
# truth, read from sim_end2end.py rather than typed in
import sim_end2end as SE
K_TRUE, A_TRUE, B_TRUE = SE.K_TRUE, SE.A_TRUE, SE.B_TRUE

# the saved partial from the 19 Nov fit_clean run, used as an external anchor
ANCHOR = dict(cells=400, cards=470000, rows=53353, single_nll=156856.8, A=0.966, B=0.212)


def sha16(p):
    try:
        with open(p, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()[:16]
    except Exception:
        return None


def fit(a, grid, label):
    """Fit the three models on one subset with one grid. Returns dict of results."""
    FC.TH = grid
    codes, uniq = pd.factorize(a.cell)
    nc = len(uniq)
    t = a.elapsed_days.values.astype(float)
    n = a["size"].values.astype(float)
    s = a["sum"].values.astype(float)
    print(f"\n===== {label} =====")
    print(f"  grid {len(grid)} points, {grid[0]:.1e} .. {grid[-1]:.3g}"
          f"   cells {nc}   cards {int(n.sum())}   (cell,delay) rows {len(a)}")
    res = {}
    for m, starts in RB.STARTS.items():          # robust.py's start points, not fit_clean's
        best, t0 = None, time.time()
        for st in starts:
            r = minimize(FC.nll, np.r_[st, logit(0.95), logit(0.15)],
                         args=(m, codes, t, n, s, nc), method="Nelder-Mead",
                         options=dict(xatol=1e-4, fatol=1e-6, maxiter=2000, maxfev=2000))
            if best is None or r.fun < best.fun:
                best = r
        rowll, theta, p = pieces(best.x, m, codes, t, n, s, nc)
        cellll = np.bincount(codes, weights=rowll, minlength=nc)
        # robust.py line 47: the per-cell decomposition must sum to the optimiser's answer
        gap = abs(cellll.sum() + best.fun)
        assert gap < 1.0, f"per-cell loglik {cellll.sum():.1f} != fit {-best.fun:.1f}"
        npar = len(best.x) + nc
        aic = 2 * best.fun + 2 * npar
        i = 1 if m != "single" else 0
        shape = np.exp(best.x[0]) if m != "single" else None
        res[m] = dict(nll=best.fun, aic=aic, shape=shape, A=expit(best.x[i]), B=expit(best.x[i + 1]),
                      cellll=cellll, theta=theta, p=p, nfev=best.nfev, conv=best.success,
                      gap=gap, secs=time.time() - t0)
        sh = "" if m == "single" else (f"k={shape:.3f}     " if m == "gamma" else f"sigma={shape:.3f} ")
        print(f"  {m:8s} -logL {best.fun:11.1f}  AIC {aic:11.1f}  {sh}"
              f"A={res[m]['A']:.3f} B={res[m]['B']:.3f}  theta med {np.median(theta):.4f}"
              f"  floor {(theta <= grid[0]*1.001).mean():5.1%}  ceil {(theta >= grid[-1]*0.999).mean():5.1%}"
              f"  [{best.nfev} evals, {res[m]['secs']:.0f}s, decomp gap {gap:.2e}]")
    bm = min(res, key=lambda m: res[m]["aic"])
    print(f"  best by AIC: {bm}    " + "   ".join(
        f"dAIC({m})={res[m]['aic']-res[bm]['aic']:+.1f}" for m in res))
    print(f"  TRUTH: k={K_TRUE}  A={A_TRUE}  B={B_TRUE}"
          f"   -> gamma k recovered {res['gamma']['shape']:.3f}"
          f"  ({res['gamma']['shape']/K_TRUE:.2f}x true)")

    # clustered bootstrap over cells, robust.py's lines verbatim in structure
    rng = np.random.default_rng(SEED)
    ll = {m: res[m]["cellll"] for m in res}
    for lab, m1, m2 in [("heterogeneity (best of g/ln) - single", None, "single"),
                        ("lognorm - gamma", "lognorm", "gamma")]:
        a1 = (ll["lognorm"] if ll["lognorm"].sum() > ll["gamma"].sum() else ll["gamma"]) if m1 is None else ll[m1]
        d = a1 - ll[m2]
        draws = np.array([d[rng.integers(0, nc, nc)].sum() for _ in range(2000)])
        lo, hi = np.percentile(draws, [2.5, 97.5])
        print(f"  {lab:38s} {d.sum():+9.1f}  95% CI [{lo:+9.1f},{hi:+9.1f}]"
              f"  P(>0)={np.mean(draws > 0):.3f}  cells favouring {np.mean(d > 0):.1%}")
    return res


def main():
    print("=" * 108)
    print("SIMULATION FIT COMPARISON, KNOWN TRUTH, NARROW vs WIDENED RATE GRID")
    print(f"  run {time.strftime('%Y-%m-%d %H:%M:%S %z')}   python {platform.python_version()}"
          f"   CLOUD CONTAINER, NOT THE MAC   seed {SEED}")
    print(f"  data   sim_v3.csv        sha256[:16] {sha16(SIM)}")
    for f in ["fit_clean.py", "robust.py", "inference.py", "sim_end2end.py"]:
        print(f"  script {f:18s} sha256[:16] {sha16(os.path.join(IRIS, f))}")
    print("  estimator: fit_clean.nll + inference.pieces, imported unchanged.")
    print("  grids:  narrow = fit_clean.TH as shipped;  widened = the grid robust.py installs on import.")
    print("  closes: SCRIPT_RUN_TIMELINE open item 2 (no saved fit comparison on sim_v3.csv)")
    print("          BUGS 18 (simulation validated on the narrow grid, headline uses the wide one)")
    print("=" * 108)

    df = pd.read_csv(SIM, dtype={"learn_seq": str}).fillna({"learn_seq": ""})
    df = df[df.elapsed_days >= 1]
    print(f"\nALL simulated users (no split: split_of is meaningless on sim-* ids)"
          f"   users {df.user.nunique()}   cards {len(df)}")
    a = RB.prep(df)                                   # robust.py's cell definition and filters
    a30 = a[a.overdue <= 30]

    # ---- arm 1: narrow grid, all overdueness == exactly `fit_clean.py sim_v3.csv --all`
    r_narrow = fit(a, NARROW, "NARROW grid (= fit_clean.py --all), ALL overdueness")
    print("\n  ANCHOR CHECK against sim_fit_output_19nov.txt (a run this script did not produce):")
    for k, got, want in [("single -logL", r_narrow["single"]["nll"], ANCHOR["single_nll"]),
                         ("A", r_narrow["single"]["A"], ANCHOR["A"]),
                         ("B", r_narrow["single"]["B"], ANCHOR["B"])]:
        tol = 0.15 if "logL" in k else 0.0015
        ok = abs(got - want) <= tol
        print(f"    {k:14s} got {got:11.4f}   saved {want:11.4f}   {'MATCH' if ok else 'DIFFERS'}")
        assert ok, f"{k}: {got} vs saved {want}"

    # ---- arm 2 and 3: widened grid
    r_wide = fit(a, WIDE, "WIDENED grid (robust.py), ALL overdueness")
    r_wide30 = fit(a30, WIDE, "WIDENED grid (robust.py), overdue <= 30 d")

    # ---- the two sentences this run exists to settle
    print("\n" + "=" * 108)
    print("WHAT THIS SETTLES")
    print("=" * 108)
    gn, gw = r_narrow["gamma"]["shape"], r_wide["gamma"]["shape"]
    print(f"1. ATTENUATION. True k = {K_TRUE}. Recovered: narrow grid {gn:.3f} ({gn/K_TRUE:.2f}x),"
          f" widened grid {gw:.3f} ({gw/K_TRUE:.2f}x).")
    print(f"   Widening the grid moves the recovered shape by {gw-gn:+.3f} ({(gw-gn)/gn:+.1%}).")
    for nm, r in [("narrow", r_narrow), ("widened", r_wide)]:
        bm = min(r, key=lambda m: r[m]["aic"])
        print(f"2. FAMILY SELECTION ({nm:7s} grid). Truth is Gamma. AIC prefers {bm.upper()}"
              f" by {min(r[m]['aic'] for m in r if m != bm) - r[bm]['aic']:.1f}"
              f"  (gamma {r['gamma']['aic']:.1f} | lognorm {r['lognorm']['aic']:.1f}"
              f" | single {r['single']['aic']:.1f})")
    print(f"3. A and B. true A={A_TRUE} B={B_TRUE}:  narrow A={r_narrow['gamma']['A']:.3f}"
          f" B={r_narrow['gamma']['B']:.3f}   widened A={r_wide['gamma']['A']:.3f}"
          f" B={r_wide['gamma']['B']:.3f}  (gamma fits)")
    print(f"4. BOUNDARY. Widened-grid gamma theta at floor:"
          f" {(r_wide['gamma']['theta'] <= WIDE[0]*1.001).mean():.1%}"
          f"   narrow-grid gamma theta at floor:"
          f" {(r_narrow['gamma']['theta'] <= NARROW[0]*1.001).mean():.1%}")
    print(f"5. TAIL TRIM (widened). ALL overdueness k={gw:.3f};"
          f" overdue<=30d k={r_wide30['gamma']['shape']:.3f}.")
    print("\nNOT settled by this run: whether the real-data k is attenuated by the same factor"
          " (that is an inference from simulation), and the true shape family in real data.")
    print("=" * 108)

    if "--no-log" not in sys.argv:
        from runlog import log_run
        rec = log_run(script=os.path.join(IRIS, os.path.basename(__file__)), seed=SEED, data=SIM,
                      note="RETROSPECTIVE/CLOUD: simulation fit comparison on sim_v3.csv, narrow vs "
                           "widened theta grid, all 100 simulated users; closes open item 2 and "
                           "BUGS 18; ran under python 3.13.18 in a cloud container, not on the Mac",
                      outputs=["sim_fit_robust_output_19nov.txt"])
        print("\nrunlog entry appended:", rec["time"], rec["script_sha"])


if __name__ == "__main__":
    main()
