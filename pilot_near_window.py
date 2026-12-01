"""Pilot test near the period-3 window (k = 2 to 5). Superseded by sweep_window_err.py."""
import numpy as np

rng = np.random.default_rng(1)
r_t = 1 + np.sqrt(8)   # start of the period-3 window, ~3.828427
eps = 0.1

def attractor_points(r, N, transient=20000):
    x = rng.uniform(0.05, 0.95, N)
    for _ in range(transient):
        x = r * x * (1 - x)
    return x

def lyap(r, N=200, n=50000):
    x = attractor_points(r, N)
    s = np.zeros(N)
    for _ in range(n):
        s += np.log(np.maximum(np.abs(r * (1 - 2 * x)), 1e-300))
        x = r * x * (1 - x)
    return s.mean() / n

def horizons(r, d0, N=2000, nmax=100000):
    a = attractor_points(r, N)
    b = a + d0
    T = np.full(N, -1)
    for n in range(1, nmax + 1):
        a = r * a * (1 - a)
        b = r * b * (1 - b)
        hit = (T < 0) & (np.abs(a - b) >= eps)
        T[hit] = n
        if (T > 0).all():
            break
    return T

for k in [2, 3, 4, 5]:
    r = r_t - 10.0**-k
    lam = lyap(r)
    print(f"\nr = r_t - 1e-{k}   lambda = {lam:.4f}")
    for d0 in [1e-6, 1e-8, 1e-10, 1e-12]:
        T = horizons(r, d0)
        T = T[T > 0]
        pred = np.log(eps / d0) / lam
        print(f"  d0={d0:.0e}  formula={pred:7.1f}  median={np.median(T):7.1f}  "
              f"mean={T.mean():7.1f}  90th pct={np.percentile(T, 90):7.1f}  "
              f"median/formula={np.median(T)/pred:.2f}")
