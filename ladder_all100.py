"""
WITHIN-CELL LADDER, ALL 100 USERS, with user-level intervals and leave-out stress tests.

Pre-registered: PREDICTION_ladder_all100_2026-11-03.txt, written before this was run.
NOT a replication — the point estimates on all 100 users were already known from overdue.py.
Only the user-level intervals and the leave-out tests are new. Say so wherever this is reported.

Definitions identical to overdue.py / ladder_leaveout.py.
Usage: python3 ladder_all100.py v3.csv
"""
import sys, numpy as np, pandas as pd

SEED, NB = 20261008, 2000
LABS = ["early", "on time", "1", "2-3", "4-7", "8-14", "15-30", "31+"]
EDGES = [-100000, -1, 0, 1, 3, 7, 14, 30, 100000]
DEV = {"1": -1.3, "2-3": -4.0, "4-7": -5.9, "8-14": -8.7, "15-30": -12.1, "31+": -22.8}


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
    g = (d.groupby(["cell", "ob"], observed=True).recalled.agg(["mean", "size"])
           .reset_index().join(base, on="cell").dropna())
    g["w"] = np.minimum(g["size"], g.n0); g["num"] = g.w * (g["mean"] - g.p0)
    g["user"] = g.cell.str.split("|").str[0]
    u = g.groupby(["user", "ob"], observed=True).agg(num=("num", "sum"), den=("w", "sum"),
                                                     cards=("size", "sum")).reset_index()
    return u, int(cs.loc[ok].n.sum()), len(ok)


def main(path):
    df = pd.read_csv(path, dtype={"learn_seq": str}).fillna({"learn_seq": ""})
    u, ncards, ncells = per_user_sums(df)
    piv_num = u.pivot(index="user", columns="ob", values="num").reindex(columns=LABS).fillna(0.0)
    piv_den = u.pivot(index="user", columns="ob", values="den").reindex(columns=LABS).fillna(0.0)
    N, D = piv_num.values, piv_den.values
    nu = len(piv_num)
    base = N.sum(0) / np.maximum(D.sum(0), 1e-12)
    print(f"ALL 100 USERS: users with usable cells {nu}, usable cells {ncells}, cards {ncards}")
    print(f"PRE-REGISTERED: PREDICTION_ladder_all100_2026-11-03.txt  (intervals + leave-out only; "
          f"point estimates already known from overdue.py)")

    rng = np.random.default_rng(SEED)
    draws = np.empty((NB, len(LABS)))
    for b in range(NB):
        idx = rng.integers(0, nu, nu)
        draws[b] = N[idx].sum(0) / np.maximum(D[idx].sum(0), 1e-12)
    lo, hi = np.percentile(draws, [2.5, 97.5], axis=0)

    print(f"\nLADDER with USER-LEVEL bootstrap 95% CI ({NB} draws, seed {SEED}), pp:")
    print(f"  {'bin':8s} {'all100':>8s} {'95% CI':>18s} {'users':>6s} {'cards':>8s}   dev")
    for i, l in enumerate(LABS):
        ci = f"[{lo[i]*100:+.1f}, {hi[i]*100:+.1f}]"
        cards = int(u.loc[u.ob == l, "cards"].sum())
        dv = f"{DEV[l]:+.1f}" if l in DEV else ""
        print(f"  {l:8s} {base[i]*100:+8.1f} {ci:>18s} {int((D[:, i] > 0).sum()):6d} {cards:8d}   {dv}")

    # P1 monotonicity over the late rungs
    late = [LABS.index(x) for x in ["1", "2-3", "4-7", "8-14", "15-30", "31+"]]
    mono = all(base[late[i + 1]] < base[late[i]] for i in range(len(late) - 1))
    excl = {LABS[i]: bool(hi[i] < 0) for i in late}
    print(f"\nP1 monotone across late rungs: {'HELD' if mono else 'DID NOT HOLD'}")
    print(f"P3 every late rung CI excludes zero: "
          f"{'HELD' if all(excl.values()) else 'DID NOT HOLD -> ' + str([k for k, v in excl.items() if not v])}")
    print(f"P2 magnitudes vs dev (pp difference): "
          + " ".join(f"{l}:{base[LABS.index(l)]*100 - DEV[l]:+.1f}" for l in DEV))

    tot_n, tot_d = N.sum(0), D.sum(0)
    loo = (tot_n - N) / np.maximum(tot_d - D, 1e-12)
    print("\nLEAVE-ONE-USER-OUT range (pp):")
    for i, l in enumerate(LABS):
        m = D[:, i] > 0
        print(f"  {l:8s} {loo[m, i].min()*100:+6.1f} .. {loo[m, i].max()*100:+6.1f}")

    j = LABS.index("31+")
    contrib = pd.Series(-N[:, j], index=piv_num.index).sort_values(ascending=False)
    pos = contrib[contrib > 0].sum()
    print("\nTOP CONTRIBUTORS to the 31+ drop:")
    for uid, c in contrib.head(5).items():
        print(f"  {uid:42s} contribution share {c/pos:6.1%}   weight share "
              f"{D[piv_num.index.get_loc(uid), j]/tot_d[j]:6.1%}")
    print(f"  top 5 hold {contrib.head(5).sum()/pos:.1%} of the summed positive contribution")

    for k in (1, 5):
        keep = ~piv_num.index.isin(list(contrib.index[:k]))
        Nk, Dk = N[keep], D[keep]; nk = int(keep.sum())
        r = Nk.sum(0) / np.maximum(Dk.sum(0), 1e-12)
        rng = np.random.default_rng(SEED)
        dr = np.array([Nk[(ix := rng.integers(0, nk, nk))].sum(0) / np.maximum(Dk[ix].sum(0), 1e-12)
                       for _ in range(NB)])
        l2, h2 = np.percentile(dr, [2.5, 97.5], axis=0)
        print(f"\nREMOVE top {k} -> ladder (pp): " + " ".join(f"{l}:{v*100:+.1f}" for l, v in zip(LABS, r)))
        print(f"   31+ 95% CI [{l2[j]*100:+.1f}, {h2[j]*100:+.1f}]"
              f"   F3 (31+ above -10): {'TRIGGERED' if r[j]*100 > -10 else 'not triggered'}")


if __name__ == "__main__":
    main(sys.argv[1])
