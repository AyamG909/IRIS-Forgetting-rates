"""
LADDER ROBUSTNESS: does the within-cell ladder (overdue.py Panel B) depend on a few users?   (POST-HOC, 3 Nov 2026)

Uses overdue.py's exact definition: cell = user|learn_seq|n_learn_days; sched = modal elapsed_days in the cell;
overdue = elapsed_days - sched; usable cells >= 30 cards and >= 3 distinct delays; each (cell, bin) contributes
(bin recall - the cell's own on-time recall) with weight min(n_bin, n_on_time).

Per bin the ladder value is  sum_u num_u / sum_u den_u  with num_u = sum of w*diff and den_u = sum of w over user u's
(cell, bin) rows. That makes user-level resampling and leave-user-out exact and cheap.

Scope: reproduces the all-100 headline as a CHECK only, then every robustness number is on the DEV users
(split_of == "dev", 49 users). The 51 held-out users get no new analysis here.

Usage: python3 ladder_leaveout.py v3.csv
"""
import sys, os, hashlib, numpy as np, pandas as pd

SEED, NB = 20261008, 2000
LABS = ["early", "on time", "1", "2-3", "4-7", "8-14", "15-30", "31+"]
EDGES = [-100000, -1, 0, 1, 3, 7, 14, 30, 100000]

def split_of(user):  # identical to fit_models.py
    return "dev" if int(hashlib.md5(str(user).encode()).hexdigest(), 16) % 2 == 0 else "confirm"

def per_user_sums(df):
    df = df[df.elapsed_days >= 1].copy()
    df["cell"] = df.user + "|" + df.learn_seq + "|" + df.n_learn_days.astype(str)
    mode = df.groupby("cell").elapsed_days.agg(lambda x: x.mode().iat[0]).rename("sched")
    df = df.join(mode, on="cell"); df["overdue"] = df.elapsed_days - df.sched
    cs = df.groupby("cell").agg(n=("recalled", "size"), nd=("elapsed_days", "nunique"))
    ok = cs[(cs.n >= 30) & (cs.nd >= 3)].index
    d = df[df.cell.isin(ok)].copy()
    d["ob"] = pd.cut(d.overdue, EDGES, labels=LABS)
    base = d[d.overdue == 0].groupby("cell").recalled.agg(["mean", "size"]).rename(columns={"mean": "p0", "size": "n0"})
    g = d.groupby(["cell", "ob"], observed=True).recalled.agg(["mean", "size"]).reset_index().join(base, on="cell").dropna()
    g["w"] = np.minimum(g["size"], g.n0); g["num"] = g.w * (g["mean"] - g.p0)
    g["user"] = g.cell.str.split("|").str[0]
    u = g.groupby(["user", "ob"], observed=True).agg(num=("num", "sum"), den=("w", "sum"), cards=("size", "sum")).reset_index()
    return u, int(cs.loc[ok].n.sum()), len(ok)

def ladder(u):
    s = u.groupby("ob", observed=True)[["num", "den"]].sum()
    return (s.num / s.den).reindex(LABS)

def main(path):
    df = pd.read_csv(path, dtype={"learn_seq": str}).fillna({"learn_seq": ""})
    # ---- check: all 100 users, must match overdue.py ----
    u_all, ncards, ncells = per_user_sums(df)
    print(f"CHECK (all users, as overdue.py): usable cells {ncells}, cards {ncards}")
    print("  ladder (pp):", " ".join(f"{k}:{v*100:+.1f}" for k, v in ladder(u_all).items()))

    dev = df[df.user.map(split_of) == "dev"]
    u, ncards, ncells = per_user_sums(dev)
    users = u.user.unique()
    print(f"\nDEV ONLY: users with usable cells {len(users)}, usable cells {ncells}, cards {ncards}")
    base = ladder(u)
    print("  ladder (pp):", " ".join(f"{k}:{v*100:+.1f}" for k, v in base.items()))

    # user-level bootstrap
    piv_num = u.pivot(index="user", columns="ob", values="num").reindex(columns=LABS).fillna(0.0)
    piv_den = u.pivot(index="user", columns="ob", values="den").reindex(columns=LABS).fillna(0.0)
    N, D = piv_num.values, piv_den.values
    rng = np.random.default_rng(SEED)
    draws = np.empty((NB, len(LABS)))
    for b in range(NB):
        idx = rng.integers(0, len(users), len(users))
        draws[b] = N[idx].sum(0) / np.maximum(D[idx].sum(0), 1e-12)
    lo, hi = np.percentile(draws, [2.5, 97.5], axis=0)
    print(f"\nUSER-LEVEL bootstrap ({NB} draws, seed {SEED}), 95% CI in pp:")
    for i, l in enumerate(LABS):
        print(f"  {l:8s} {base[l]*100:+6.1f}   [{lo[i]*100:+6.1f}, {hi[i]*100:+6.1f}]   users in bin {int((D[:, i] > 0).sum())}")

    # leave-one-user-out range
    tot_n, tot_d = N.sum(0), D.sum(0)
    loo = (tot_n - N) / np.maximum(tot_d - D, 1e-12)
    print("\nLEAVE-ONE-USER-OUT range (pp), min..max across users:")
    for i, l in enumerate(LABS):
        m = D[:, i] > 0
        print(f"  {l:8s} {loo[m, i].min()*100:+6.1f} .. {loo[m, i].max()*100:+6.1f}")

    # remove top-k users by contribution to the 31+ bin (largest weighted drop)
    j = LABS.index("31+")
    contrib = pd.Series(-N[:, j], index=piv_num.index).sort_values(ascending=False)
    share = (contrib / contrib[contrib > 0].sum()).head(5)
    print("\nTOP CONTRIBUTORS to the 31+ drop (user, share of summed positive contribution, share of 31+ weight):")
    for uid, sh in share.items():
        print(f"  {uid:42s} {sh:6.1%}   weight share {D[piv_num.index.get_loc(uid), j]/tot_d[j]:6.1%}")
    for k in (1, 5):
        drop = list(contrib.index[:k])
        keep = ~piv_num.index.isin(drop)
        r = N[keep].sum(0) / D[keep].sum(0)
        print(f"\nREMOVE top {k} by 31+ contribution -> ladder (pp):", " ".join(f"{l}:{v*100:+.1f}" for l, v in zip(LABS, r)))
        # same users removed, bootstrap over the remaining
        rng = np.random.default_rng(SEED)
        Nk, Dk = N[keep], D[keep]; nk = keep.sum()
        dr = np.array([Nk[(ix := rng.integers(0, nk, nk))].sum(0) / np.maximum(Dk[ix].sum(0), 1e-12) for _ in range(NB)])
        l2, h2 = np.percentile(dr, [2.5, 97.5], axis=0)
        print("   31+ bin 95% CI (user-level):", f"[{l2[j]*100:+.1f}, {h2[j]*100:+.1f}]")

if __name__ == "__main__":
    main(sys.argv[1])
