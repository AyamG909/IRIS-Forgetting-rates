"""
Stratified fit (DEV users only). Delay is chosen by the scheduler from learning performance, so it is confounded with
card difficulty. diag.py showed recall differs hugely by learning history (prior_again). Here every model is fitted
SEPARATELY inside strata of prior_again (0, 1, 2+) so delay is compared only among cards with similar learning history.
Prints per-stratum params and the summed AIC / saturated gap.   Usage: python3 fit_stratified.py first_reviews.csv
"""
import sys, numpy as np, pandas as pd
from scipy.special import expit
from fit_models import fit, NRATE, split_of
from runlog import log_run

def desc(m, th):
    r = th[:NRATE[m]]
    return (f"lambda={np.exp(r[0]):.4f}" if m == "single" else f"k={np.exp(r[0]):.2f} beta={np.exp(r[1]):.1f}" if m == "gamma"
            else f"mu={r[0]:.2f} sigma={np.exp(r[1]):.2f}") + f"  A={expit(th[NRATE[m]]):.3f} B={expit(th[NRATE[m]+1]):.3f}"

df = pd.read_csv(sys.argv[1]); df = df[df.elapsed_days >= 1].copy()
df["delay"] = df.elapsed_days.astype(int); df = df[df.user.map(split_of) == "dev"]
df["stratum"] = np.minimum(df.prior_again, 2).astype(int)
tot_aic = {m: 0.0 for m in NRATE}; tot_sat = 0.0; tot_n = 0
for st, g in df.groupby("stratum"):
    a = g.groupby("delay").agg(n=("recalled", "size"), s=("recalled", "sum")).reset_index()
    d, n, s = (a[c].values.astype(float) for c in ("delay", "n", "s"))
    sat = -(s*np.log(np.clip(s/n, 1e-9, 1)) + (n-s)*np.log(np.clip(1-s/n, 1e-9, 1))).sum()
    print(f"\n=== stratum prior_again={'2+' if st==2 else st}: {int(n.sum())} cards, {len(d)} delays ===")
    for m in NRATE:
        f = fit(m, d, n, s); aic = 2*f.fun + 2*(NRATE[m]+2); tot_aic[m] += aic
        print(f"  {m:8s} -logL {f.fun:9.1f}  AIC {aic:9.1f}  {desc(m, f.x)}")
    print(f"  saturated -logL {sat:9.1f}"); tot_sat += sat; tot_n += n.sum()
print("\nSUMMED over strata, AIC:", {m: round(v, 1) for m, v in tot_aic.items()}, " saturated -logL:", round(tot_sat, 1))
log_run(script=__file__, seed=0, data=sys.argv[1], note="stratified dev fit")
