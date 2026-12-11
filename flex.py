"""
Is the long-delay misfit caused by the SHAPE FAMILY (Gamma/lognormal too light-tailed) or by something the model class
cannot express at all? Replace the parametric rate distribution with a free K-atom discrete distribution:
    nu in {v_1..v_K} with weights w, rescaled so E[nu] = 1   ->   R(x) = sum_j w_j exp(-v_j x)   (closed form, no grid)
As K grows this approximates ANY rate distribution, so:
  K-atom fits the tail  -> the rate distribution simply is not Gamma or lognormal (a positive finding; the fitted atoms are printed)
  K-atom still misfits  -> A*R(theta*t)+B*(1-R(.)) is the wrong model, whatever the rate distribution (a stronger, different finding)
Also reports the fit with boundary cells dropped (cells whose theta_c sits at the end of its grid carry no shape information).
Usage: python3 flex.py v3.csv [K]      (default K=4)
"""
import sys, numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy import stats
from scipy.special import expit, logit, softmax
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import fit_clean as FC
from fit_clean import MIN_CARDS, MIN_DELAYS
from fit_models import split_of
from runlog import log_run

SEED = 20261008
FC.TH = np.exp(np.linspace(np.log(1e-7), np.log(20.0), 140))

def unpack(par, K):
    v = np.exp(par[:K]); w = softmax(np.r_[0.0, par[K:2*K-1]])
    v = v / (w @ v)                                  # enforce E[nu] = 1 so only the SHAPE is estimated
    return v, w, expit(par[2*K-1]), expit(par[2*K])

def nllK(par, K, cell, t, n, s, ncell):
    v, w, A, B = unpack(par, K)
    x = np.outer(FC.TH, t)                                               # (theta, row)
    R = np.tensordot(w, np.exp(-v[:, None, None] * x[None]), axes=(0, 0))
    p = np.clip(A*R + B*(1-R), 1e-9, 1-1e-9)
    ll = s*np.log(p) + (n-s)*np.log1p(-p)
    tot = np.empty((len(FC.TH), ncell))
    for j in range(len(FC.TH)): tot[j] = np.bincount(cell, weights=ll[j], minlength=ncell)
    return -tot.max(axis=0).sum()

def percell(par, K, cell, t, n, s, ncell):
    v, w, A, B = unpack(par, K)
    x = np.outer(FC.TH, t)
    R = np.tensordot(w, np.exp(-v[:, None, None] * x[None]), axes=(0, 0))
    p = np.clip(A*R + B*(1-R), 1e-9, 1-1e-9)
    ll = s*np.log(p) + (n-s)*np.log1p(-p)
    tot = np.empty((len(FC.TH), ncell))
    for j in range(len(FC.TH)): tot[j] = np.bincount(cell, weights=ll[j], minlength=ncell)
    b = tot.argmax(axis=0)
    return ll[b[cell], np.arange(len(t))], FC.TH[b], p[b[cell], np.arange(len(t))]

def starts_for(K):
    """start from a discretised Gamma(k=0.23) and lognormal(sigma=1.8) - the parametric fits - plus a wide spread"""
    q = (np.arange(K) + 0.5) / K
    out = []
    for name in ("gamma", "lognorm", "wide"):
        if name == "gamma":   v = stats.gamma.ppf(q, a=0.23, scale=1/0.23)
        elif name == "lognorm": v = stats.lognorm.ppf(q, s=1.8, scale=np.exp(-1.8**2/2))
        else:                 v = np.exp(np.linspace(-4, 4, K))
        v = np.clip(v, 1e-4, 1e4)
        out.append(np.r_[np.log(v), np.zeros(K-1), logit(0.95), logit(0.15)])
    return out

def fitK(K, cell, t, n, s, nc):
    best = None
    for par in starts_for(K):
        r = minimize(nllK, par, args=(K, cell, t, n, s, nc), method="Powell",
                     options=dict(xtol=1e-4, ftol=1e-7, maxiter=40000, maxfev=12000))
        if best is None or r.fun < best.fun: best = r
    return best

def report(a, K, label):
    codes, uniq = pd.factorize(a.cell); nc = len(uniq)
    t, n, s = a.elapsed_days.values.astype(float), a["size"].values.astype(float), a["sum"].values.astype(float)
    print(f"\n===== {label}: cells {nc}  cards {int(n.sum())}  rows {len(a)} =====")
    f = fitK(K, codes, t, n, s, nc)
    v, w, A, B = unpack(f.x, K)
    o = np.argsort(v)
    print(f"  {K}-atom  -logL {f.fun:10.1f}   A={A:.3f} B={B:.3f}   params {len(f.x)}+{nc}")
    print("   rate atoms (relative to mean 1): " + "  ".join(f"nu={v[i]:.3g} w={w[i]:.3f}" for i in o))
    print(f"   implied: {100*w[o][v[o]<0.1].sum():.0f}% of cards forget >10x slower than average")
    rowll, theta, p = percell(f.x, K, codes, t, n, s, nc)
    a = a.assign(obs=s/n, p=p, w=n)
    b = pd.cut(a.overdue, [-100000,-1,0,1,3,7,14,30,100000], labels=["early","on time","1","2-3","4-7","8-14","15-30","31+"])
    r = a.groupby(b, observed=True).apply(lambda x: pd.Series({"observed": np.average(x.obs, weights=x.w),
        "predicted": np.average(x.p, weights=x.w), "cards": int(x.w.sum())}), include_groups=False)
    r["obs - pred"] = r.observed - r.predicted
    print("  observed vs predicted recall by overdueness:"); print(r.round(4).to_string())
    return np.bincount(codes, weights=rowll, minlength=nc), theta, f.fun

def main(path, K=4):
    df = pd.read_csv(path, dtype={"learn_seq": str}).fillna({"learn_seq": ""})
    df = df[(df.elapsed_days >= 1) & (df.user.map(split_of) == "dev")].copy()
    df["cell"] = df.user + "|" + df.learn_seq + "|" + df.n_learn_days.astype(str)
    g = df.groupby("cell").agg(n=("recalled", "size"), nd=("elapsed_days", "nunique"))
    df = df[df.cell.isin(g[(g.n >= MIN_CARDS) & (g.nd >= MIN_DELAYS)].index)]
    sched = df.groupby("cell").elapsed_days.agg(lambda x: x.mode().iat[0]).rename("sched")
    a = df.groupby(["cell", "elapsed_days"]).recalled.agg(["size", "sum"]).reset_index().join(sched, on="cell")
    a["overdue"] = a.elapsed_days - a.sched
    _, theta, _ = report(a, K, f"{K}-atom, all cells")
    cells = pd.factorize(a.cell)[1]
    inner = set(cells[(theta > FC.TH[0]*1.001) & (theta < FC.TH[-1]*0.999)])
    report(a[a.cell.isin(inner)], K, f"{K}-atom, boundary cells dropped ({len(inner)} of {len(cells)} kept)")
    log_run(script=__file__, seed=SEED, data=path, note=f"flexible {K}-atom rate distribution")

if __name__ == "__main__":
    if len(sys.argv) < 2: sys.exit(__doc__)
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 4)
