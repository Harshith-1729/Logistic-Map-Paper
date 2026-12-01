"""Lyapunov exponent of the logistic map: curve over r and the four table values.
Produces the values in Table 1 of the paper (500 transient, 1000 analysed iterations)."""
import numpy as np
import matplotlib.pyplot as plt

def lyapunov_curve(r_values, x0=0.5, transient=500, n=1000, eps=1e-300):
    """Lyapunov exponent of the logistic map for each r (vectorised over r)."""
    r = np.asarray(r_values, dtype=float)
    x = np.full_like(r, x0)
    for _ in range(transient):
        x = r * x * (1 - x)
    s = np.zeros_like(r)
    for _ in range(n):
        s += np.log(np.maximum(np.abs(r * (1 - 2 * x)), eps))
        x = r * x * (1 - x)
    return s / n

r_values = np.linspace(0.5, 4.0, 2000)
lam = lyapunov_curve(r_values)

print("Table values (lambda):")
for r0 in [2.5, 3.2, 3.5, 3.9]:
    print(f"  r = {r0}: lambda = {lyapunov_curve([r0])[0]:.4f}")

plt.figure(figsize=(10, 5))
plt.plot(r_values, lam, color="blue")
plt.axhline(0, color="black", linestyle="--")
plt.ylim(-2, 1)
plt.title("Lyapunov Exponent vs r for Logistic Map")
plt.xlabel("r")
plt.ylabel("Lyapunov exponent λ")
plt.grid(True)
plt.savefig("lyapunov_exponent_draft.png", dpi=200)
plt.close()
