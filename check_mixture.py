"""
Numerical checker for YOUR derivation (fill in `your_formula`).
Setup: each card i has decay rate lam_i ~ Gamma(shape=k, rate=beta). Recall probability of card i at delay t is exp(-lam_i * t).
Population-average recall R(t) = E[exp(-lam t)].
Step 1 (you, on paper): derive R(t) in closed form. Step 2: put it in your_formula and run this file.
The check integrates the mixture numerically and also by Monte Carlo, so a wrong formula shows up as a large error.
"""
import numpy as np
from scipy import integrate, stats

def numeric_R(t, k, beta):
    pdf = lambda lam: stats.gamma.pdf(lam, a=k, scale=1.0/beta)
    return integrate.quad(lambda lam: np.exp(-lam*t)*pdf(lam), 0, np.inf, limit=200)[0]

def mc_R(t, k, beta, n=2_000_000, seed=1):
    rng = np.random.default_rng(seed)
    lam = rng.gamma(shape=k, scale=1.0/beta, size=n)
    return np.exp(-lam*t).mean()

def your_formula(t, k, beta):
    return (1 + t / beta) ** (-k)

if __name__ == "__main__":
    for k, beta in [(0.5, 1.0), (1.0, 1.0), (2.0, 0.5), (5.0, 3.0)]:
        for t in [0.1, 1.0, 10.0, 100.0]:
            n, m = numeric_R(t, k, beta), mc_R(t, k, beta)
            try:
                f = your_formula(t, k, beta); err = abs(f - n)
                print(f"k={k} beta={beta} t={t:6.1f}  numeric={n:.6f}  MC={m:.6f}  yours={f:.6f}  |err|={err:.2e}")
            except NotImplementedError as e:
                print(f"k={k} beta={beta} t={t:6.1f}  numeric={n:.6f}  MC={m:.6f}   (formula not filled in)")
