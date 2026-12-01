import numpy as np
import sys

rng = np.random.default_rng(2)
r_t = 1 + np.sqrt(8)
eps = 0.1

def attractor_points(r, N, transient=100000):
    x = rng.uniform(0.05, 0.95, N)
    for _ in range(transient):
        x = r * x * (1 - x)
    return x

def lyap(r, N=200, n=500000):
    x = attractor_points(r, N)
    s = np.zeros(N)
    for _ in range(n):
        s += np.log(np.maximum(np.abs(r * (1 - 2 * x)), 1e-300))
        x = r * x * (1 - x)
    return s.mean() / n, (s / n).std() / np.sqrt(N)

def horizons(r, d0, N=2000, nmax=200000):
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
    return T[T > 0]

def fit(Ts, L, nboot=300):
    med = np.array([np.median(T) for T in Ts])
    B, A = np.polyfit(L, med, 1)
    boots = np.array([np.polyfit(L, [np.median(rng.choice(T, T.size)) for T in Ts], 1)
                      for _ in range(nboot)])
    sB, sA = boots.std(axis=0)
    return A, sA, B, sB, med

d0s = np.array([1e-5, 1e-7, 1e-9, 1e-11, 1e-13])
L = np.log(eps / d0s)

ks = [float(k) for k in sys.argv[1:]] or [4, 4.5, 5, 5.5, 6, 6.5]
for k in ks:
    r = r_t - 10.0**-k
    lam, slam = lyap(r)
    Ts = [horizons(r, d0) for d0 in d0s]
    A, sA, B, sB, med = fit(Ts, L)
    lam_eff, s_lam_eff = 1 / B, sB / B**2
    tail = np.percentile(Ts[-1], 90) / np.median(Ts[-1])
    print(f"k={k}  lambda={lam:.4f}+/-{slam:.4f}  lam_eff={lam_eff:.4f}+/-{s_lam_eff:.4f}  "
          f"ratio={lam_eff/lam:.3f}  A={A:.1f}+/-{sA:.1f}  tail90/med={tail:.2f}  "
          f"medians={med.tolist()}", flush=True)
