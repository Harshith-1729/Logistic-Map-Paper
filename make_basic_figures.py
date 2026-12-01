"""Background figures for the paper, in the same style as the window figures:
time series (2x2), bifurcation diagram, Lyapunov curve, sensitivity."""
import numpy as np
import matplotlib.pyplot as plt

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, GREY = "#257de0", "#9a9a9a"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": AXIS,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False})
R_T3 = 1 + np.sqrt(8)
R_T5 = 3.738172375265962

def style(ax):
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)

def title(fig, main, sub=None):
    fig.text(0.01, 0.985, main, color=INK, fontsize=12, va="top")
    if sub:
        fig.text(0.01, 0.935, sub, color=INK2, fontsize=9, va="top")

# ---- Time series, 2x2 ----
fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharex=True, sharey=True)
cases = [(2.5, "r = 2.5: fixed point"), (3.2, "r = 3.2: period 2"),
         (3.5, "r = 3.5: period 4"), (3.9, "r = 3.9: chaos")]
for ax, (r, lab) in zip(axes.flat, cases):
    style(ax)
    x = np.empty(101)
    x[0] = 0.5
    for n in range(100):
        x[n + 1] = r * x[n] * (1 - x[n])
    ax.plot(np.arange(101), x, color=BLUE if r == 3.9 else GREY, linewidth=1.2,
            marker="o", markersize=2.5)
    ax.set_title(lab, color=INK, fontsize=10.5, loc="left")
    ax.set_ylim(0, 1)
for ax in axes[1]:
    ax.set_xlabel("iteration n")
for ax in axes[:, 0]:
    ax.set_ylabel("$x_n$")
title(fig, "From a fixed point to chaos as r increases", "First 100 iterations from $x_0 = 0.5$.")
fig.tight_layout(rect=(0, 0, 1, 0.92))
fig.savefig("fig_timeseries.png", dpi=200)
plt.close(fig)

# ---- Bifurcation diagram ----
rs = np.linspace(2.5, 4.0, 3000)
x = np.full_like(rs, 0.5)
for _ in range(1000):
    x = rs * x * (1 - x)
pts_r, pts_x = [], []
for _ in range(250):
    x = rs * x * (1 - x)
    pts_r.append(rs.copy())
    pts_x.append(x.copy())
fig, ax = plt.subplots(figsize=(10, 5))
ax.scatter(np.concatenate(pts_r), np.concatenate(pts_x), s=0.02, color=INK, alpha=0.35,
           linewidths=0, rasterized=True)
for rt, lab in [(3.5699, "onset of chaos\n≈ 3.57"), (R_T5, "period-5\nwindow"), (R_T3, "period-3\nwindow")]:
    ax.axvline(rt, color=BLUE, linewidth=0.8, linestyle="--")
    ax.text(rt - 0.008, 1.02, lab, color=BLUE, fontsize=8.5, ha="right", va="bottom")
ax.set_xlim(2.5, 4.0)
ax.set_ylim(0, 1)
ax.set_xlabel("r")
ax.set_ylabel("long-term values of $x_n$")
ax.spines["left"].set_color(AXIS)
title(fig, "Period doubling leads to chaos, interrupted by periodic windows",
      "After 1000 transient iterations, the next 250 values are plotted for each r.")
fig.tight_layout(rect=(0, 0, 1, 0.88))
fig.savefig("bifurcation.png", dpi=200)
plt.close(fig)

# ---- Lyapunov curve (500 transient, 1000 analysed, as in the Methods) ----
rs = np.linspace(0.5, 4.0, 2000)
x = np.full_like(rs, 0.5)
for _ in range(500):
    x = rs * x * (1 - x)
s = np.zeros_like(rs)
for _ in range(1000):
    s += np.log(np.maximum(np.abs(rs * (1 - 2 * x)), 1e-300))
    x = rs * x * (1 - x)
lam = s / 1000
fig, ax = plt.subplots(figsize=(10, 4.6))
style(ax)
ax.axhline(0, color=INK2, linewidth=1)
ax.plot(rs, lam, color=BLUE, linewidth=1)
ax.annotate("λ(3.9) ≈ 0.496", xy=(3.9, 0.496), xytext=(3.25, 0.75), color=INK2, fontsize=9,
            arrowprops=dict(arrowstyle="-", color=INK2, linewidth=0.8))
ax.set_ylim(-2, 1)
ax.set_xlim(0.5, 4.0)
ax.set_xlabel("r")
ax.set_ylabel("Lyapunov exponent λ")
title(fig, "λ turns positive at the onset of chaos and dips negative in periodic windows",
      "500 transient and 1000 analysed iterations per r; display clipped to [−2, 1].")
fig.tight_layout(rect=(0, 0, 1, 0.88))
fig.savefig("lyapunov_exponent.png", dpi=200)
plt.close(fig)

# ---- Sensitivity: single pair vs ensemble at r = 3.9 ----
r, d0, eps, lam39 = 3.9, 1e-8, 0.1, 0.49601
a, b = 0.5, 0.5 + d0
single = []
for _ in range(80):
    a, b = r * a * (1 - a), r * b * (1 - b)
    single.append(abs(b - a))
rng = np.random.default_rng(0)
xa = rng.uniform(0.05, 0.95, 5000)
for _ in range(500):
    xa = r * xa * (1 - xa)
xb = xa + d0
mean_log = []
for _ in range(80):
    xa, xb = r * xa * (1 - xa), r * xb * (1 - xb)
    mean_log.append(np.log(np.abs(xb - xa)).mean())
n = np.arange(1, 81)
fig, ax = plt.subplots(figsize=(8, 4.8))
style(ax)
ax.semilogy(n, single, color=GREY, linewidth=1, marker="o", markersize=2.5, label="single pair from $x_0 = 0.5$")
ax.semilogy(n, np.exp(mean_log), color=BLUE, linewidth=2, label="5000-pair ensemble (geometric mean)")
ax.semilogy(n, d0 * np.exp(lam39 * n), color=INK2, linestyle="--", linewidth=1, label="$\\delta_0 e^{\\lambda n}$, λ = 0.496")
ax.axhline(eps, color=INK2, linewidth=0.8, linestyle=":")
ax.text(79, eps / 6, "tolerance ε = 0.1", color=INK2, fontsize=8.5, ha="right")
ax.set_ylim(1e-17, 3)
ax.annotate("$x_0 = 0.5$ is the critical point ($f' = 0$):\nthe first step shrinks the gap to ~$4\\times10^{-16}$",
            xy=(1, single[0]), xytext=(38, 3e-16), color=INK2, fontsize=8.5,
            arrowprops=dict(arrowstyle="-", color=INK2, linewidth=0.8))
ax.set_xlim(0, 80)
ax.set_xlabel("iteration n")
ax.set_ylabel("separation $|x_n - y_n|$")
ax.legend(frameon=False, fontsize=8.5, labelcolor=INK2, loc="center right")
title(fig, "Errors grow at the rate λ; the single pair loses its head start at $x_0 = 0.5$",
      "r = 3.9, initial separation $\\delta_0 = 10^{-8}$.")
fig.tight_layout(rect=(0, 0, 1, 0.88))
fig.savefig("sensitivity.png", dpi=200)
plt.close(fig)
print("saved")
