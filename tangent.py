"""Locate the tangent (saddle-node) bifurcation that opens a period-p window.

Solves f^p(x) = x and (f^p)'(x) = 1 for (x, r) with Newton's method.
Validated on period 3, where the exact answer is r_t = 1 + sqrt(8).
"""
import numpy as np
from scipy.optimize import fsolve

def fp_and_deriv(x, r, p):
    d = 1.0
    for _ in range(p):
        d *= r * (1 - 2 * x)
        x = r * x * (1 - x)
    return x, d

def tangent_point(p, r_guess, x_guesses):
    best = None
    for x0 in x_guesses:
        def F(v):
            x, r = v
            fx, d = fp_and_deriv(x, r, p)
            return [fx - x, d - 1]
        sol, info, ier, _ = fsolve(F, [x0, r_guess], full_output=True, xtol=1e-15)
        if ier == 1 and abs(sol[1] - r_guess) < 0.01 and 0 < sol[0] < 1:
            res = np.abs(F(sol)).max()
            if best is None or res < best[2]:
                best = (sol[0], sol[1], res)
    return best

if __name__ == "__main__":
    xs = np.linspace(0.05, 0.95, 37)
    x3, r3, res3 = tangent_point(3, 3.8284, xs)
    print(f"period 3: r_t = {r3:.15f}  exact 1+sqrt(8) = {1+np.sqrt(8):.15f}  diff = {r3-(1+np.sqrt(8)):.2e}")
    x5, r5, res5 = tangent_point(5, 3.7382, xs)
    print(f"period 5: r_t = {r5:.15f}  residual = {res5:.1e}")
