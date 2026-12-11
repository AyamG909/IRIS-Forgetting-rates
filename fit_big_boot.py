"""
BOOTSTRAP INTERVAL FOR THE LARGE-SAMPLE WITHIN-CELL FIT (companion to fit_big.py).

WHY THIS EXISTS. fit_big.py fits one model per invocation and saves the fitted parameters
to fit_big_results.json, but it computes no interval -- there is no resampling code in it.
The file named fit_big_bootstrap.json (29 Oct 17:59) holds four fields, and its "het_gain"
is exactly 816385.5216875677 - 803805.746615577, i.e. a subtraction of two saved -logL
values, not a bootstrap. The interval [+10,237.7, +15,217.1] quoted in NEW_RESULTS_29_30_OCT
and INTERVIEW_PREP has NO source anywhere in this folder. This script computes the missing
interval so the number quoted has a saved parent. The 29 Oct interval stays retracted; the
interval printed here is a new result with this run's date.

METHOD. Parameters are NOT refitted. The fitted parameter vectors saved on 29 Oct are read
back from fit_big_results.json and the per-cell log-likelihoods are recomputed at those
parameters using inference.pieces() -- the same function robust.py uses for the headline
+695.2 interval. Each model's per-cell log-likelihoods are then checked to sum to the -logL
saved on 29 Oct (robust.py's line-47 assertion). That check is what makes this a bootstrap
OF the 29 Oct fit rather than of a new one: it passes only if the likelihood evaluated here
agrees with the likelihood that was optimised then.

Two resampling levels, both with parameters held fixed:
  cells  -- 2,000 draws, identical to robust.py line 64, so the interval is directly
            comparable with the headline +695.2 CI [+350.2, +1167.0].
  users  -- 2,000 draws over the users contributing cells, the coarser clustering that
            userboot.py applies to the headline fit. Cells inside one user are not
            independent, so this is the more conservative of the two.

WHAT THE INTERVALS COVER. Sampling variation across cells (and across users). NOT parameter
uncertainty -- the fit is not redone inside each draw. Same caveat as the headline interval.

SCOPE WARNING, carried over from fit_big.py unchanged. The 400 disjoint users were already
seen in descriptive analysis, so this is a ROBUSTNESS CHECK AT SCALE, not a confirmatory
test. The pre-registered confirmatory test is robust.py --confirm on the 51 held-out users.

Usage: python3 fit_big_boot.py [v3_400new.csv]
"""
import sys, os, json, time
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fit_clean as FC
from fit_clean import MIN_CARDS, MIN_DELAYS
from inference import pieces
from runlog import log_run

SEED = 20261008          # the project's bootstrap seed (robust.py line 21)
NDRAW = 2000             # robust.py line 64
DATA = "v3_400new.csv"
RESULTS = "fit_big_results.json"
OUT_TXT = "fit_big_boot_output.txt"
OUT_CSV = "fit_big_percell_gains.csv"

# robust.py's widened theta grid, copied from fit_big.py line 35 so the likelihood here is
# the one that was optimised on 29 Oct. pieces() reads FC.TH live.
FC.TH = np.exp(np.linspace(np.log(1e-7), np.log(20.0), 140))

EXPECT_CELLS, EXPECT_CARDS = 4964, 2551294   # from fit_big_results.json, all three records


def build(path):
    """Cell aggregation copied line-for-line from fit_big.py build(), plus the cell labels,
    which fit_big.py does not return and which the user-level bootstrap needs."""
    df = pd.read_csv(path, dtype={"learn_seq": str}).fillna({"learn_seq": ""})
    df = df[df.elapsed_days >= 1].copy()
    df["cell"] = df.user + "|" + df.learn_seq + "|" + df.n_learn_days.astype(str)
    g = df.groupby("cell").agg(n=("recalled", "size"), nd=("elapsed_days", "nunique"))
    df = df[df.cell.isin(g[(g.n >= MIN_CARDS) & (g.nd >= MIN_DELAYS)].index)]
    a = df.groupby(["cell", "elapsed_days"]).recalled.agg(["size", "sum"]).reset_index()
    codes, uniq = pd.factorize(a.cell)
    return (codes, a.elapsed_days.values.astype(float), a["size"].values.astype(float),
            a["sum"].values.astype(float), len(uniq), len(a), np.asarray(uniq))


def ci(draws):
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return lo, hi, float(np.mean(draws > 0))


def main(path=DATA):
    lines = []
    def say(s=""):
        print(s); lines.append(s)

    say(f"fit_big_boot.py   run {time.strftime('%Y-%m-%d %H:%M:%S %z')}")
    say(f"python {sys.version.split()[0]}  numpy {np.__version__}  pandas {pd.__version__}")
    say(f"data {path}   seed {SEED}   draws {NDRAW}")
    say("parameters are NOT refitted; they are read from " + RESULTS + " (29 Oct)")
    say()

    recs = json.load(open(RESULTS))
    par = {}
    for r in recs:
        if r["start"] == "dev" and r["data"] == path:
            par[r["model"]] = (np.array(r["x"], dtype=float), r["nll"], r["cells"], r["cards"])
    missing = {"single", "gamma", "lognorm"} - set(par)
    if missing:
        sys.exit(f"missing saved fits for {sorted(missing)} in {RESULTS}")

    codes, t, n, s, nc, nrows, uniq = build(path)
    say(f"cells {nc:,}   cards {int(n.sum()):,}   (cell,delay) rows {nrows:,}")
    assert nc == EXPECT_CELLS, f"cell count {nc} != fit_big's {EXPECT_CELLS}"
    assert int(n.sum()) == EXPECT_CARDS, f"card count {int(n.sum())} != fit_big's {EXPECT_CARDS}"
    say(f"cell and card counts match fit_big_results.json exactly, so the cell build is identical")

    users = np.array([c.split("|")[0] for c in uniq])
    uu, uidx = np.unique(users, return_inverse=True)
    say(f"users contributing cells: {len(uu)}  (of the 400 disjoint users in the sample)")
    say()

    # per-cell log-likelihoods at the 29 Oct parameters, and the agreement check
    say("VERIFICATION -- per-cell log-likelihoods must sum to the -logL saved on 29 Oct")
    say(f"  {'model':9s} {'saved -logL':>14s} {'recomputed':>14s} {'difference':>12s}")
    cellll = {}
    for m in ("single", "gamma", "lognorm"):
        x, saved_nll, _, _ = par[m]
        rowll, theta, _ = pieces(x, m, codes, t, n, s, nc)
        cellll[m] = np.bincount(codes, weights=rowll, minlength=nc)
        got = -cellll[m].sum()
        say(f"  {m:9s} {saved_nll:14,.1f} {got:14,.1f} {got - saved_nll:+12.4f}")
        assert abs(got - saved_nll) < 1.0, (
            f"{m}: recomputed -logL {got:.1f} differs from saved {saved_nll:.1f} by more than 1.0; "
            "the likelihood here is not the one optimised on 29 Oct -- do not use this interval")
    say("  all three within robust.py's 1.0 tolerance -> this bootstraps the 29 Oct fit")
    say()

    best_het = "lognorm" if cellll["lognorm"].sum() > cellll["gamma"].sum() else "gamma"
    say(f"best heterogeneous model by total log-likelihood: {best_het}")
    say(f"  (fit_big_bootstrap.json recorded best_het = lognorm)")
    say()

    rng = np.random.default_rng(SEED)
    comparisons = [
        (f"heterogeneity ({best_het}) - single", cellll[best_het] - cellll["single"]),
        ("gamma - single",                       cellll["gamma"]  - cellll["single"]),
        ("lognorm - gamma",                      cellll["lognorm"] - cellll["gamma"]),
    ]

    say("CELL-LEVEL BOOTSTRAP (resample cells, parameters fixed; robust.py line 64)")
    for lab, d in comparisons:
        draws = np.array([d[rng.integers(0, nc, nc)].sum() for _ in range(NDRAW)])
        lo, hi, p = ci(draws)
        say(f"  {lab:34s} {d.sum():+10.1f}  95% CI [{lo:+9.1f}, {hi:+9.1f}]  "
            f"P(>0)={p:.3f}  cells favouring {np.mean(d > 0):.1%}")
    say()

    say("USER-LEVEL BOOTSTRAP (resample users, parameters fixed; userboot.py's clustering)")
    nu = len(uu)
    for lab, d in comparisons:
        utot = np.bincount(uidx, weights=d, minlength=nu)
        draws = np.array([utot[rng.integers(0, nu, nu)].sum() for _ in range(NDRAW)])
        lo, hi, p = ci(draws)
        say(f"  {lab:34s} {utot.sum():+10.1f}  95% CI [{lo:+9.1f}, {hi:+9.1f}]  "
            f"P(>0)={p:.3f}  users favouring {np.mean(utot > 0):.1%}")
    say()

    # concentration of the gain, the question jackknife.py asks of the headline fit
    d = cellll[best_het] - cellll["single"]
    utot = np.bincount(uidx, weights=d, minlength=nu)
    order = np.argsort(-utot)
    tot = utot.sum()
    say("CONCENTRATION of the heterogeneity gain across users")
    say(f"  largest single user: {utot[order[0]]:+.1f} = {utot[order[0]]/tot:.1%} of the total")
    say(f"  top 5 users:         {utot[order[:5]].sum():+.1f} = {utot[order[:5]].sum()/tot:.1%}")
    say(f"  users with a positive net gain: {np.mean(utot > 0):.1%} of {nu}")
    say(f"  drop the largest user: {tot - utot[order[0]]:+.1f}")
    say(f"  drop the top 5 users:  {tot - utot[order[:5]].sum():+.1f}")
    say()

    cards_per_cell = np.bincount(codes, weights=n, minlength=nc)
    pd.DataFrame({
        "cell": uniq, "user": users, "cards": cards_per_cell.astype(int),
        "ll_single": cellll["single"], "ll_gamma": cellll["gamma"],
        "ll_lognorm": cellll["lognorm"], "gain_best_minus_single": d,
    }).to_csv(OUT_CSV, index=False)
    say(f"per-cell log-likelihoods and gains written to {OUT_CSV} ({nc:,} rows)")
    say("  -> that file is the saved parent of every interval above; the bootstrap is a")
    say("     resampling of its gain column and can be re-checked without refitting")

    open(OUT_TXT, "w").write("\n".join(lines) + "\n")
    log_run(script=__file__, seed=SEED, data=path,
            note=(f"bootstrap interval for the large-sample within-cell fit; parameters reused from "
                  f"{RESULTS} (29 Oct), NOT refitted; per-cell -logL verified against saved values; "
                  f"cells={nc} cards={int(n.sum())} users={nu} best_het={best_het} "
                  f"gain={d.sum():.1f}; supplies the interval fit_big.py never computed and "
                  f"retracts the unsourced [+10237.7,+15217.1]"),
            outputs=[OUT_TXT, OUT_CSV])
    print(f"\nwrote {OUT_TXT} and {OUT_CSV}, and logged the run")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else DATA)
