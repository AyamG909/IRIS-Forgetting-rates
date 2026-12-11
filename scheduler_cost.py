"""
WHAT THE BIAS COSTS. A scheduler picks the next review interval by solving p(t) = target retention.
Two fitted models, both from THIS project's dev data:
  NAIVE     - fitted to the pooled, scheduler-confounded curve   (fit_models.py)
  CORRECTED - fitted within cells, on overdueness only            (robust.py, widened grid)
If the corrected model is right, a scheduler built on the naive fit recommends the wrong intervals.
This prints how wrong, and what retention the naive schedule actually delivers.
Usage: python3 scheduler_cost.py
"""
import sys, numpy as np
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from runlog import log_run

# NAIVE: pooled fit, p(t) = A e^{-lam t} + B (1 - e^{-lam t})
N_LAM, N_A, N_B = 0.0096, 0.847, 0.540
# CORRECTED: within-cell fit, nu ~ Gamma(k, mean 1) so R(x) = (1 + x/k)^(-k), x = theta * t
C_K, C_A, C_B = 0.232, 0.993, 0.000
THETA = {"typical card (median)": 0.0541, "slow-forgetting card (10th pct)": 0.0137, "fast-forgetting card (90th pct)": 0.30}

def p_naive(t):  R = np.exp(-N_LAM*t); return N_A*R + N_B*(1-R)
def p_true(t, th): R = (1 + th*t/C_K)**(-C_K); return C_A*R + C_B*(1-R)

def invert(f, target, lo=1e-4, hi=1e5):
    if f(lo) < target: return np.nan                      # target unreachable under this model
    if f(hi) > target: return np.inf
    for _ in range(200):
        m = np.sqrt(lo*hi)
        if f(m) > target: lo = m
        else: hi = m
    return np.sqrt(lo*hi)

def report():
    print("The naive model's ceiling: best possible recall under it is "
          f"{p_naive(0):.3f}, so any retention target above {p_naive(0):.1%} is unreachable by a scheduler built on it.\n")
    for label, th in THETA.items():
        print(f"=== {label}:  theta = {th}/day ===")
        print(f"{'target':>7} {'naive says':>11} {'correct':>9} {'ratio':>7} {'actually gets':>14} {'shortfall':>10}")
        for tgt in (0.70, 0.75, 0.80, 0.84):
            tn, tc = invert(p_naive, tgt), invert(lambda t: p_true(t, th), tgt)
            if np.isnan(tn) or np.isnan(tc): continue
            got = p_true(tn, th)
            print(f"{tgt:>7.0%} {tn:>9.1f} d {tc:>7.1f} d {tn/tc:>6.2f}x {got:>13.1%} {tgt-got:>+9.1%}")
        tn, tc = invert(p_naive, 0.80), invert(lambda t: p_true(t, th), 0.80)
        print(f"  reviews per card per year at an 80% target:  naive schedule {365/tn:.1f},  corrected {365/tc:.1f}"
              f"   ({365/tc - 365/tn:+.1f} per card per year)\n")
    print("Read: 'ratio' is how many times longer the naive scheduler waits. 'actually gets' is the retention that schedule")
    print("delivers if the corrected model is right. The naive fit is biased by the scheduler's own choice of delays,")
    print("so a system fitted this way waits too long and the learner forgets more than the target allows.")
    log_run(script=__file__, seed=0, data="fitted parameters", note="cost of the confounded fit to a scheduler")


if __name__ == "__main__":
    report()
