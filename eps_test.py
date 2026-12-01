"""Open problem #7: why is the ensemble mean-log horizon (35) above the formula (32.5) at r = 3.9?

Hypothesis: saturation. As separations approach the attractor size, growth slows,
so the mean of ln|separation| reaches ln(eps) late. If so, the gap should shrink
for smaller tolerances eps, while the per-pair median stays close to the formula.
"""
import numpy as np

rng = np.random.default_rng(0)
r, d0, N, nmax = 3.9, 1e-8, 5000, 120
lam = 0.4964

x = rng.uniform(0.05, 0.95, N)
for _ in range(500):
    x = r * x * (1 - x)
a, b = x.copy(), x + d0
logsep = np.empty((nmax + 1, N))
logsep[0] = np.log(np.abs(b - a))
for n in range(1, nmax + 1):
    a = r * a * (1 - a)
    b = r * b * (1 - b)
    logsep[n] = np.log(np.abs(b - a))
mean_log = logsep.mean(axis=1)

print("eps      formula  meanlog_T  gap   median_first_cross")
for eps in [0.1, 0.03, 0.01, 0.001, 0.0001]:
    pred = np.log(eps / d0) / lam
    T_ml = int(np.argmax(mean_log >= np.log(eps)))
    crossed = logsep >= np.log(eps)
    med = np.median(np.argmax(crossed, axis=0))
    print(f"{eps:<8} {pred:7.1f}  {T_ml:9d}  {T_ml - pred:5.1f}  {med:6.1f}")
