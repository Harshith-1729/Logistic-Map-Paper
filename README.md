# Predictability and Its Limits in the Logistic Map

**Harshith Mukesh** · [Read the paper (PDF)](logistic_map_paper.pdf)

How far ahead can a chaotic system be predicted? The standard answer is that the prediction horizon is set by the Lyapunov exponent λ:

T ≈ ln(ε / δ₀) / λ

where δ₀ is the initial error and ε is the largest error you can tolerate. This project tests that estimate with large numerical simulations of the logistic map, xₙ₊₁ = r·xₙ(1 − xₙ).

## Key findings

- **In typical chaos the estimate holds.** At r = 3.9, 5,000 simulated trajectory pairs give a median horizon of 32.0 iterations, against a predicted 32.5.
- **Near periodic windows it breaks down.** Just below the period-3 and period-5 windows, the map alternates between near-regular "laminar" phases and chaotic bursts. There the horizon has a floor proportional to the mean laminar length, and it exceeds the estimate by up to 1.85× (period 3) and 2.51× (period 5).
- **Better measurements help less than expected.** Near the windows, improving the initial accuracy gains far fewer iterations than the estimate predicts.
- **The laminar phases follow theory.** Their mean length grows as (r_t − r)^(−1/2), as predicted by Pomeau–Manneville theory.

The limitations section of the paper discusses what these results do and don't show.

## Requirements

Python 3 with NumPy, SciPy and Matplotlib:

    pip install numpy scipy matplotlib

Run each script from the top folder of this repository, for example `python3 ensemble_horizon.py`.

## Scripts

| Script | What it does | Result in the paper |
|---|---|---|
| `lyapunov_check.py` | λ for r = 2.5, 3.2, 3.5 and 3.9 (500 transient, 1000 analysed iterations) | Table 1 |
| `lyap_precise.py` | λ(3.9) from 400 trajectories × 10⁶ iterations | λ = 0.49601 ± 0.00002 |
| `ensemble_horizon.py` | 5,000-pair ensemble at r = 3.9, δ₀ = 10⁻⁸ | Horizons of 32.0, 32.7 and 35 iterations (Table 2) |
| `eps_test.py` | The same ensemble with tolerances from 0.1 to 10⁻⁴ | Explains the 35 vs 32.5 gap (saturation) |
| `start_point_test.py` | Single pairs from x₀ = 0.5, 0.501, 0.3 and 0.7 | Why one pair took 63 iterations |
| `tangent.py` | Newton's method for the window edges | r_t = 1 + √8 (period 3), 3.738172375 (period 5) |
| `sweep_window_err.py` | λ, laminar lengths and horizons near a window, with bootstrap errors | Table 3; writes `data/e3.jsonl` and `data/e5.jsonl` |
| `threshold_test.py` | Laminar lengths for thresholds 0.003, 0.01 and 0.03 | Threshold caveat in Section 6 |
| `make_basic_figures.py` | Time series, bifurcation diagram, Lyapunov curve, sensitivity plot | Figures 1–4 |
| `make_figures.py` | Window figures and log–log slopes, from `data/` | Figures 5–7 |

The window results in `data/` take about 10 minutes per window to regenerate:

    python3 sweep_window_err.py 3 3.828427124746190 4 4.5 5 5.5 6 6.5 > data/e3.jsonl
    python3 sweep_window_err.py 5 3.738172375265962 4 4.5 5 5.5 6 6.5 > data/e5.jsonl

Results can differ slightly between NumPy versions and random seeds. Medians near the windows vary by up to about 5% between runs.

## Superseded scripts

The `superseded/` folder holds earlier versions kept as a record of how the method developed. They aren't needed to reproduce the paper.

| Script | Replaced by |
|---|---|
| `pilot_near_window.py` | `sweep_window_err.py` (first test near the period-3 window) |
| `near_window.py` | `sweep_window_err.py` (first sweep, fitted offsets) |
| `laminar.py` | `sweep_window_err.py` (first laminar-length measurement) |
| `sweep_window.py` | `sweep_window_err.py` (same, without error bars) |
| `analyse.py` | `make_figures.py` (quick ratio summary) |

## Licence

- Code: MIT Licence (see LICENSE)
- Paper and figures: Creative Commons Attribution 4.0 International, CC BY 4.0 (see LICENSE-CC-BY-4.0.txt)
