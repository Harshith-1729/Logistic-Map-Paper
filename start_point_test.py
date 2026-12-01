"""Why the single pair from x0 = 0.5 took 63 iterations at r = 3.9.
x0 = 0.5 is the critical point (f' = 0), so the first step squares the initial error."""
import numpy as np

r, d0, lam = 3.9, 1e-8, 0.49601
a, b = 0.5, 0.5 + d0
a1, b1 = r * a * (1 - a), r * b * (1 - b)
print("separation after step 1:", abs(b1 - a1), "  r*d0^2 =", r * d0 ** 2)
print("predicted crossing ~ 1 + ln(0.1/sep1)/lam =", 1 + np.log(0.1 / abs(b1 - a1)) / lam)
for x0 in [0.5, 0.501, 0.3, 0.7]:
    a, b = x0, x0 + d0
    for n in range(1, 300):
        a, b = r * a * (1 - a), r * b * (1 - b)
        if abs(a - b) >= 0.1:
            break
    print("x0 =", x0, " horizon =", n)
