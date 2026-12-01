import json, sys, numpy as np
eps = 0.1
rows = [json.loads(l) for f in sys.argv[1:] for l in open(f)]
rows.sort(key=lambda r: (r["period"], r["k"]))
for r in rows:
    L = np.log(eps / np.array(r["d0"]))
    lam, ell = r["lambda"], r["laminar"]
    med = np.array(r["median"])
    print(f"p={r['period']} k={r['k']:<4} lam={lam:.4f} ell={ell:7.1f} lam*ell={lam*ell:5.1f} "
          f"x=[{' '.join(f'{v:.2f}' for v in L/(lam*ell))}] "
          f"med/formula=[{' '.join(f'{v:.2f}' for v in med/(L/lam))}] "
          f"T(1e-5)/ell={med[0]/ell:.2f}")
