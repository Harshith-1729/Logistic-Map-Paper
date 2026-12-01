"""Prediction horizon at r = 3.9 from an ensemble of 5000 trajectory pairs.
Produces the ensemble growth rate (0.4962) and the horizons 32.0 / 32.7 / 35 in the paper."""
import numpy as np

rng = np.random.default_rng(0)
r, d0, tol = 3.9, 1e-8, 0.1
N, nmax = 5000, 120

# Start from points on the attractor (after a transient), N pairs in parallel
x = rng.uniform(0.05, 0.95, N)
for _ in range(500):
    x = r * x * (1 - x)

a = x.copy()
b = x + d0
logsep = np.empty((nmax + 1, N))
logsep[0] = np.log(np.abs(b - a))
for n in range(1, nmax + 1):
    a = r * a * (1 - a)
    b = r * b * (1 - b)
    logsep[n] = np.log(np.abs(b - a))

mean_log = logsep.mean(axis=1)

# 1. Growth rate from the ensemble-mean log-separation (early linear window)
slope = np.polyfit(np.arange(0, 25), mean_log[:25], 1)[0]

# 2. Horizon from the ensemble-mean curve: first n where mean ln|sep| >= ln(tol)
T_meanlog = np.argmax(mean_log >= np.log(tol))

# 3. Per-pair first-passage times
crossed = np.exp(logsep) >= tol
has = crossed.any(axis=0)
first = np.argmax(crossed, axis=0)[has]

print(f"Ensemble growth rate        = {slope:.4f}  (lambda = 0.4964)")
print(f"Predicted horizon           = {np.log(tol/d0)/0.4964:.1f}")
print(f"Ensemble mean-log horizon   = {T_meanlog}")
print(f"Per-pair median first-cross = {np.median(first):.1f}")
print(f"Per-pair mean first-cross   = {first.mean():.1f}")
print(f"Pairs that never crossed    = {N - has.sum()}")
