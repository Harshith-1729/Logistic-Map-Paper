"""How much does the laminar threshold c change the mean laminar length (and so T/<l>)?"""
import numpy as np
rng = np.random.default_rng(5)
def lam_mean(r, p, c, N=100, steps=150000):
    x = rng.uniform(0.05, 0.95, N)
    for _ in range(100000):
        x = r * x * (1 - x)
    X = np.empty((steps + p, N)); X[0] = x
    for n in range(1, steps + p):
        X[n] = r * X[n-1] * (1 - X[n-1])
    lam = np.abs(X[p:] - X[:-p]) < c
    out = []
    for j in range(N):
        d = np.diff(np.concatenate(([0], lam[:, j].astype(np.int8), [0])))
        s, e = np.where(d == 1)[0], np.where(d == -1)[0]
        keep = (s > 0) & (e < lam.shape[0])
        out.append((e - s)[keep])
    L = np.concatenate(out); L = L[L >= p]
    return L.mean()
T5 = {(3, 6): 512.5, (3, 6.5): 938.0, (5, 6): 335.0, (5, 6.5): 590.0}
rts = {3: 1 + np.sqrt(8), 5: 3.738172375265962}
for (p, k), T in T5.items():
    r = rts[p] - 10.0 ** -k
    vals = {c: lam_mean(r, p, c) for c in (0.003, 0.01, 0.03)}
    print(f"p={p} k={k}: " + "  ".join(f"c={c}: l={v:.0f} T/l={T/v:.2f}" for c, v in vals.items()), flush=True)
