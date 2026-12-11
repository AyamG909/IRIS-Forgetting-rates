"""
Figures for the poster, paper and video. Recomputes everything from the data - no numbers are typed in.
Usage:  python3 figures.py v3.csv [sim_v3.csv]
Writes fig1_inversion.png/.pdf, fig2_falsification.png/.pdf and, if the simulated file is given, fig3_simulation.png/.pdf
Needs matplotlib:  pip3 install matplotlib
"""
import sys, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from runlog import log_run

SURF, INK, INK2 = "#fcfcfb", "#0b0b0b", "#52514e"
BLUE, ORANGE, GREY = "#2a78d6", "#eb6834", "#b8b7b0"
SEED = 20261008
OD_BINS = [-100000, -1, 0, 1, 3, 7, 14, 30, 100000]
OD_LAB  = ["early", "on\ntime", "1", "2-3", "4-7", "8-14", "15-30", "31+"]

plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.edgecolor": "#d8d7d0", "axes.linewidth": 0.8, "font.size": 10,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.grid": True,
    "grid.color": "#e8e7e0", "grid.linewidth": 0.7, "lines.linewidth": 2, "lines.markersize": 7})

def prep(path):
    df = pd.read_csv(path, dtype={"learn_seq": str}).fillna({"learn_seq": ""})
    df = df[df.elapsed_days >= 1].copy()
    df["cell"] = df.user + "|" + df.learn_seq + "|" + df.n_learn_days.astype(str)
    df = df.join(df.groupby("cell").elapsed_days.agg(lambda x: x.mode().iat[0]).rename("sched"), on="cell")
    df["overdue"] = df.elapsed_days - df.sched
    return df

def panelA(df):
    """recall by SCHEDULED interval, on-time cards only -> the confounded comparison"""
    on = df[df.overdue == 0]
    b = pd.cut(on.sched, [0, 1, 2, 3, 5, 8, 15, 30, 60, 120, 100000],
               labels=["1", "2", "3", "4-5", "6-8", "9-15", "16-30", "31-60", "61-120", "120+"])
    g = on.groupby(b, observed=True).recalled.agg(["mean", "size"])
    g["se"] = np.sqrt(g["mean"] * (1 - g["mean"]) / g["size"])
    return g[g["size"] >= 200]

def panelB(df, rng):
    """recall change vs the same cell's on-time recall, by overdueness -> the clean comparison"""
    cs = df.groupby("cell").agg(n=("recalled", "size"), nd=("elapsed_days", "nunique"))
    d = df[df.cell.isin(cs[(cs.n >= 30) & (cs.nd >= 3)].index)].copy()
    d["ob"] = pd.cut(d.overdue, OD_BINS, labels=OD_LAB)
    base = d[d.overdue == 0].groupby("cell").recalled.agg(["mean", "size"]).rename(columns={"mean": "p0", "size": "n0"})
    g = d.groupby(["cell", "ob"], observed=True).recalled.agg(["mean", "size"]).reset_index().join(base, on="cell").dropna()
    g["w"] = np.minimum(g["size"], g.n0); g["diff"] = g["mean"] - g.p0
    rows = []
    for lab, gg in g.groupby("ob", observed=True):
        if gg.w.sum() == 0: continue
        est = np.average(gg["diff"], weights=gg.w)
        cl = gg.cell.values; uniq = np.unique(cl)
        draws = []
        for _ in range(400):
            pick = rng.choice(uniq, len(uniq))
            sub = gg[gg.cell.isin(set(pick))]
            if sub.w.sum() > 0: draws.append(np.average(sub["diff"], weights=sub.w))
        rows.append((lab, est, np.std(draws), int(gg["size"].sum())))
    return pd.DataFrame(rows, columns=["lab", "est", "se", "n"]).set_index("lab").reindex([l for l in OD_LAB]).dropna()

def fig1(df, tag=""):
    rng = np.random.default_rng(SEED)
    A, B = panelA(df), panelB(df, rng)
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.3))
    x = np.arange(len(A))
    ax[0].errorbar(x, A["mean"] * 100, yerr=A.se * 100, color=ORANGE, marker="o", capsize=3, zorder=3)
    ax[0].set_xticks(x); ax[0].set_xticklabels(A.index, fontsize=9)
    ax[0].set_xlabel("scheduled interval (days)"); ax[0].set_ylabel("recall (%)")
    ax[0].set_title("A.  As usually measured\ndelay chosen by the scheduler", color=ORANGE, loc="left")
    lo = A["mean"].iloc[0] * 100; hi = A["mean"].max() * 100
    ax[0].annotate(f"recall RISES\n{lo:.1f}% → {hi:.1f}%", xy=(x[A["mean"].argmax()], hi),
                   xytext=(0.42, 0.18), textcoords="axes fraction", fontsize=9.5, color=ORANGE, weight="bold",
                   arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.4))
    xb = np.arange(len(B))
    ax[1].axhline(0, color=GREY, lw=1.2, zorder=1)
    ax[1].errorbar(xb, B.est * 100, yerr=B.se * 100, color=BLUE, marker="o", capsize=3, zorder=3)
    ax[1].set_xticks(xb); ax[1].set_xticklabels(B.index, fontsize=9)
    ax[1].set_xlabel("days overdue"); ax[1].set_ylabel("recall change vs on time (pp)")
    ax[1].set_title("B.  Using delay the scheduler did not choose\nsame cards, learning history held fixed", color=BLUE, loc="left")
    ax[1].annotate(f"recall FALLS\n0 → {B.est.iloc[-1]*100:.0f} pp", xy=(xb[-1], B.est.iloc[-1] * 100),
                   xytext=(0.08, 0.22), textcoords="axes fraction", fontsize=9.5, color=BLUE, weight="bold",
                   arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.4))
    for a in ax: a.spines[["top", "right"]].set_visible(False)
    n = len(df); fig.suptitle(f"The same {n:,} flashcard reviews, two comparisons{tag}", fontsize=12.5, weight="bold", x=0.01, ha="left")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    for e in ("png", "pdf"): fig.savefig(f"fig1_inversion.{e}", dpi=300)
    print("fig1_inversion.png/.pdf written")
    print("  panel A:", " ".join(f"{i}={v*100:.1f}%" for i, v in A["mean"].items()))
    print("  panel B:", " ".join(f"{i.strip().replace(chr(10),' ')}={v*100:+.1f}pp" for i, v in B.est.items()))

def fig2(df):
    on = df[(df.overdue == 0) & (df.review_day >= 0)].copy()
    day = df[df.review_day >= 0].groupby(["user", "review_day"]).card_id.size().rename("load")
    on = on.join(day, on=["user", "review_day"])
    cs = on.groupby("cell").recalled.agg(["size", "mean"])
    on = on[on.cell.isin(cs[cs["size"] >= 30].index)].join(cs["mean"].rename("cm"), on="cell")
    on["dev"] = on.recalled - on.cm
    b = pd.cut(on.load, [0, 5, 10, 20, 40, 80, 160, 100000], labels=["1-5", "6-10", "11-20", "21-40", "41-80", "81-160", "160+"])
    g = on.groupby(b, observed=True).dev.agg(["mean", "size", "std"])
    g["se"] = g["std"] / np.sqrt(g["size"])
    rng = np.random.default_rng(SEED); B = panelB(df, rng)
    fig, ax = plt.subplots(figsize=(6.8, 4.3))
    ax.axhspan(B.est.min() * 100, 0, color=GREY, alpha=0.30, zorder=1)
    ax.text(0.03, 0.10, f"size of the overdueness effect\nwe are trying to measure\n(0 to {B.est.min()*100:.0f} pp)",
            transform=ax.transAxes, fontsize=9, color=INK2, va="bottom")
    ax.axhline(0, color=GREY, lw=1.2, zorder=2)
    x = np.arange(len(g))
    ax.errorbar(x, g["mean"] * 100, yerr=g.se * 100, color=BLUE, marker="o", capsize=3, zorder=3)
    ax.set_xticks(x); ax.set_xticklabels(g.index, fontsize=9)
    ax.set_xlabel("cards reviewed that day"); ax.set_ylabel("recall change vs cell mean (pp)")
    ax.set_title("Falsification test: on-time cards only\nrecall is flat across review load, so a busy-day effect\ncannot explain the overdueness result", loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    for e in ("png", "pdf"): fig.savefig(f"fig2_falsification.{e}", dpi=300)
    print("fig2_falsification.png/.pdf written")
    print("  load bins:", " ".join(f"{i}={v*100:+.2f}pp" for i, v in g["mean"].items()))

def fig3(real, sim):
    rng = np.random.default_rng(SEED)
    Bs = panelB(sim, rng)
    def byexact(df):
        on = df[df.overdue == 0]
        g = on.groupby("sched").recalled.agg(["mean", "size"])
        return g[g["size"] >= 500]
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.3))
    for d, lab, c, m in ((real, "real Anki logs", ORANGE, "o"), (sim, "simulation, true curve known", BLUE, "s")):
        g = byexact(d)
        ax[0].plot(g.index.values, g["mean"].values * 100, color=c, marker=m, label=lab, zorder=3)
    ax[0].set_xscale("log")
    tk = sorted(set(np.r_[byexact(real).index.values, byexact(sim).index.values]))
    ax[0].set_xticks(tk); ax[0].set_xticklabels([str(int(v)) for v in tk], fontsize=9)
    ax[0].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax[0].set_xlabel("scheduled interval (days, log scale)"); ax[0].set_ylabel("recall (%)")
    ax[0].set_title("The inversion is reproduced from known parts\nsimulated scheduler assigns delay from learning performance", loc="left")
    ax[0].legend(frameon=False, fontsize=9, loc="lower right")
    xb = np.arange(len(Bs))
    ax[1].axhline(0, color=GREY, lw=1.2, zorder=1)
    ax[1].errorbar(xb, Bs.est * 100, yerr=Bs.se * 100, color=BLUE, marker="s", capsize=3, zorder=3)
    ax[1].set_xticks(xb); ax[1].set_xticklabels(Bs.index, fontsize=9)
    ax[1].set_xlabel("days overdue"); ax[1].set_ylabel("recall change vs on time (pp)")
    ax[1].set_title("and the correction recovers a proper decay curve\nin the simulation, where the truth is known", loc="left")
    try:
        from sim_end2end import K_TRUE, A_TRUE, B_TRUE
        ax[1].text(0.03, 0.06, f"truth built into the simulation:\nGamma shape k = {K_TRUE}, A = {A_TRUE}, B = {B_TRUE}",
                   transform=ax[1].transAxes, fontsize=9, color=INK2, va="bottom")
    except Exception: pass
    for a in ax: a.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Validation on simulated data with a known forgetting-rate distribution", fontsize=12.5, weight="bold", x=0.01, ha="left")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    for e in ("png", "pdf"): fig.savefig(f"fig3_simulation.{e}", dpi=300)
    print("fig3_simulation.png/.pdf written")


def fig4():
    """what the confounded fit costs a scheduler: the curves, and the retention delivered"""
    from scheduler_cost import p_naive, p_true, invert, THETA
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))

    th = THETA["typical card (median)"]
    t = np.exp(np.linspace(np.log(0.5), np.log(120), 400))
    ax[0].plot(t, p_naive(t) * 100, color=ORANGE, label="naive (pooled) fit", zorder=3)
    ax[0].plot(t, p_true(t, th) * 100, color=BLUE, label="corrected (within-cell) fit", zorder=3)
    ax[0].axhline(80, color=GREY, lw=1.2, ls="--", zorder=2)
    tn, tc = invert(p_naive, 0.80), invert(lambda x: p_true(x, th), 0.80)
    got = p_true(tn, th) * 100
    for x, c in ((tc, BLUE), (tn, ORANGE)):
        ax[0].plot([x, x], [0, 80], color=c, lw=1, ls=":", zorder=2)
    ax[0].plot([tn], [got], marker="o", color=ORANGE, zorder=4)
    ax[0].annotate(f"the naive schedule waits {tn:.1f} d\nand delivers {got:.1f}%",
                   xy=(tn, got), xytext=(0.06, 0.10), textcoords="axes fraction", fontsize=9,
                   color=INK2, arrowprops=dict(arrowstyle="->", color=GREY, lw=1))
    ax[0].set_xscale("log"); ax[0].set_ylim(40, 100)
    ax[0].set_xlabel("days since the review (log scale)"); ax[0].set_ylabel("predicted recall (%)")
    ax[0].set_title(f"Same card, same 80% target:\n{tc:.1f} days vs {tn:.1f} days", loc="left")
    ax[0].legend(frameon=False, fontsize=9, loc="upper right")

    order = ["slow-forgetting card (10th pct)", "typical card (median)", "fast-forgetting card (90th pct)"]
    labs, got3 = [], []
    for lab in order:
        labs.append(lab.split(" card")[0].replace("-forgetting", "-\nforgetting"))
        got3.append(p_true(invert(p_naive, 0.80), THETA[lab]) * 100)
    xb = np.arange(len(labs))
    # grey where the naive schedule still meets the target, orange where it misses
    cols = [GREY if v >= 80 else ORANGE for v in got3]
    ax[1].bar(xb, got3, width=0.5, color=cols, zorder=3)
    ax[1].axhline(80, color=BLUE, lw=1.4, ls="--", zorder=4)
    ax[1].text(len(labs) - 0.5, 81, "80% target", color=BLUE, fontsize=9, ha="right")
    for x, v in zip(xb, got3):
        ax[1].text(x, v + 1.5, f"{v:.1f}%", ha="center", fontsize=10, weight="bold", color=INK)
    ax[1].set_xticks(xb); ax[1].set_xticklabels(labs, fontsize=9)
    ax[1].set_ylim(0, 100); ax[1].set_ylabel("retention the naive schedule delivers (%)")
    ax[1].set_title("One interval for every card, so the error is\nlargest on the fastest-forgetting material", loc="left")

    for a in ax: a.spines[["top", "right"]].set_visible(False)
    fig.suptitle("What the confounded fit costs a scheduler", fontsize=12.5, weight="bold", x=0.01, ha="left")
    fig.text(0.01, 0.005, "Illustrative: compares two models of different structure, and uses the median cell's rate "
             "as a stand-in for a typical card. Direction and scale, not a prediction for an individual learner.",
             fontsize=7.5, color=INK2)
    fig.tight_layout(rect=[0, 0.045, 1, 0.94])
    for e in ("png", "pdf"): fig.savefig(f"fig4_scheduler_cost.{e}", dpi=300)
    print("fig4_scheduler_cost.png/.pdf written")

def main(real_path, sim_path=None):
    real = prep(real_path)
    fig1(real); fig2(real)
    if sim_path: fig3(real, prep(sim_path))
    fig4()
    log_run(script=__file__, seed=SEED, data=real_path, note="figures",
            outputs=["fig1_inversion.png", "fig2_falsification.png", "fig4_scheduler_cost.png"] + (["fig3_simulation.png"] if sim_path else []))

if __name__ == "__main__":
    if len(sys.argv) < 2: sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
