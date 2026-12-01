import numpy as np

rng = np.random.default_rng(3)
r_t = 1 + np.sqrt(8)
eps = 0.1

def attractor_points(r, N, transient=100000):
    x = rng.uniform(0.05, 0.95, N)
    for _ in range(transient):
        x = r * x * (1 - x)
    return x

def laminar_lengths(r, c, N=100, steps=150000):
    """Lengths of runs where |x_{n+3} - x_n| < c (orbit shadows the ghost period-3 cycle)."""
    x = attractor_points(r, N)
    X = np.empty((steps + 3, N))
    X[0] = x
    for n in range(1, steps + 3):
        X[n] = r * X[n - 1] * (1 - X[n - 1])
    lam = np.abs(X[3:] - X[:-3]) < c
    lengths = []
    for j in range(N):
        col = lam[:, j].astype(np.int8)
        d = np.diff(np.concatenate(([0], col, [0])))
        starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]
        L = ends - starts
        # drop runs touching the edges of the record
        keep = (starts > 0) & (ends < len(col))
        lengths.append(L[keep])
    L = np.concatenate(lengths)
    return L[L >= 3]

def horizon_median(r, d0, N=2000, nmax=300000):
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
    return np.median(T[T > 0])

print("k     mean_laminar(c=0.01)  mean_laminar(c=0.03)  median_T(d0=1e-5)  T/lam(c=0.01)")
for k in [5, 5.5, 6, 6.5, 7]:
    r = r_t - 10.0**-k
    l1 = laminar_lengths(r, 0.01).mean()
    l3 = laminar_lengths(r, 0.03).mean()
    T = horizon_median(r, 1e-5)
    print(f"{k:<5} {l1:10.1f}            {l3:10.1f}            {T:10.1f}        {T/l1:.2f}", flush=True)
