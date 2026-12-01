"""Prediction horizon vs initial error just below a periodic window of the logistic map.

Usage: python3 sweep_window.py <period> <r_t> <k1> <k2> ...   (r = r_t - 10^-k)
Prints one JSON line per k: lambda, mean laminar length, median horizons per d0.
"""
import json
import sys
import numpy as np

p = int(sys.argv[1])
r_t = float(sys.argv[2])
ks = [float(k) for k in sys.argv[3:]]
rng = np.random.default_rng(10 + p)
boot_rng = np.random.default_rng(999)  # separate stream: leaves the main results unchanged
eps = 0.1
d0s = [1e-5, 1e-7, 1e-9, 1e-11, 1e-13]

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
    per = s / n
    return per.mean(), per.std(ddof=1) / np.sqrt(N)

def laminar_mean(r, c=0.01, N=100, steps=150000):
    x = attractor_points(r, N)
    X = np.empty((steps + p, N))
    X[0] = x
    for n in range(1, steps + p):
        X[n] = r * X[n - 1] * (1 - X[n - 1])
    lam = np.abs(X[p:] - X[:-p]) < c
    out = []
    for j in range(N):
        d = np.diff(np.concatenate(([0], lam[:, j].astype(np.int8), [0])))
        s, e = np.where(d == 1)[0], np.where(d == -1)[0]
        keep = (s > 0) & (e < lam.shape[0])
        out.append((e - s)[keep])
    L = np.concatenate(out)
    L = L[L >= p]
    return float(L.mean()), float(L.std(ddof=1) / np.sqrt(L.size)), int(L.size)

def horizons(r, d0, N=2000, nmax=300000):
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

for k in ks:
    r = r_t - 10.0**-k
    lam, lam_se = lyap(r)
    ell, ell_se, n_lam = laminar_mean(r)
    meds, med_se, p90 = [], [], []
    for d0 in d0s:
        T = horizons(r, d0)
        meds.append(float(np.median(T)))
        boots = [np.median(boot_rng.choice(T, T.size)) for _ in range(500)]
        med_se.append(float(np.std(boots)))
        p90.append(float(np.percentile(T, 90)))
    print(json.dumps({"period": p, "k": k, "r": r, "lambda": lam, "lambda_se": lam_se,
                      "laminar": ell, "laminar_se": ell_se, "n_laminar": n_lam, "d0": d0s,
                      "median": meds, "median_se": med_se, "p90": p90}), flush=True)
