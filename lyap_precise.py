"""High-precision Lyapunov exponent at r = 3.9: many independent trajectories, long averages."""
import numpy as np
rng = np.random.default_rng(42)
r, N, transient, n = 3.9, 400, 10000, 1_000_000
x = rng.uniform(0.05, 0.95, N)
for _ in range(transient):
    x = r * x * (1 - x)
s = np.zeros(N)
for _ in range(n):
    s += np.log(np.abs(r * (1 - 2 * x)))
    x = r * x * (1 - x)
per = s / n
print(f"lambda(3.9) = {per.mean():.5f} +/- {per.std(ddof=1)/np.sqrt(N):.5f}  ({N} trajectories x {n} iterations)")
