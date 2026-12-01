# Logistic map predictability — code

Python 3 with NumPy, SciPy and Matplotlib. Run each script from this folder.

## Scripts behind the paper (v6)

| Script | What it does | Paper result |
|---|---|---|
| `lyapunov_check.py` | λ for r = 2.5, 3.2, 3.5, 3.9 (500 transient, 1000 analysed) | Table 1 |
| `lyap_precise.py` | λ(3.9) from 400 trajectories × 10⁶ iterations | λ = 0.49601 ± 0.00002 |
| `ensemble_horizon.py` | 5000-pair ensemble at r = 3.9, δ₀ = 10⁻⁸ | Growth rate, horizons 32.0 / 32.7 / 35 (Table 2) |
| `eps_test.py` | Same ensemble with tolerances 0.1 to 10⁻⁴ | Saturation explanation of the 35 vs 32.5 gap |
| `start_point_test.py` | Single pairs from x₀ = 0.5, 0.501, 0.3, 0.7 | Why the single pair took 63 iterations |
| `tangent.py` | Newton's method for the window edges | r_t = 1 + √8 (period 3), 3.738172375 (period 5) |
| `sweep_window_err.py` | λ, laminar lengths and horizons near a window, with bootstrap errors | Table 3; writes `data/e3.jsonl`, `data/e5.jsonl` |
| `threshold_test.py` | Laminar lengths for thresholds 0.003, 0.01, 0.03 | Threshold dependence in Section 6 |
| `make_basic_figures.py` | Time series, bifurcation diagram, Lyapunov curve, sensitivity plot | Figures 1–4 |
| `make_figures.py` | Window figures and log–log slopes, from `data/` | Figures 5–7, slopes −0.50 / −0.49 |

To regenerate the window data (about 10 minutes per window):

```
python3 sweep_window_err.py 3 3.828427124746190 4 4.5 5 5.5 6 6.5 > data/e3.jsonl
python3 sweep_window_err.py 5 3.738172375265962 4 4.5 5 5.5 6 6.5 > data/e5.jsonl
```

## Superseded (kept for the record)

| Script | Replaced by |
|---|---|
| `superseded/pilot_near_window.py` | `sweep_window_err.py` (first test near the period-3 window, k = 2–5) |
| `superseded/near_window.py` | `sweep_window_err.py` (first sweep with fitted offsets) |
| `superseded/laminar.py` | `sweep_window_err.py` (first laminar-length measurement) |
| `superseded/sweep_window.py` | `sweep_window_err.py` (same, without error bars) |
| `superseded/analyse.py` | `make_figures.py` (quick ratio summary) |
