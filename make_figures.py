"""Paper figures for the near-window predictability results (both windows)."""
import json
import numpy as np
import matplotlib.pyplot as plt

eps = 0.1
rows = [json.loads(l) for f in ["data/e3.jsonl", "data/e5.jsonl"]
        for l in open(f)]
by = {3: sorted([r for r in rows if r["period"] == 3], key=lambda r: r["k"]),
      5: sorted([r for r in rows if r["period"] == 5], key=lambda r: r["k"])}

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
COL = {3: "#257de0", 5: "#f47230"}
BLUES = ["#84b9f3", "#519ced", "#2370cd", "#1757ac", "#0f4a96", "#0e3d7e"]
ORANGES = ["#f8b48f", "#f6955f", "#f47230", "#d95d1f", "#b54a15", "#8f3a10"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": AXIS,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False})

def style(ax):
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)

# ---- Figure 1: horizon in Lyapunov times vs ln(eps/d0), one panel per window ----
fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
for ax, p, shades in [(axes[0], 3, BLUES), (axes[1], 5, ORANGES)]:
    style(ax)
    L = np.log(eps / np.array(by[p][0]["d0"]))
    ax.plot([0, 30], [0, 30], color=INK2, linestyle="--", linewidth=1.2)
    ax.text(8.2, 10.3, "formula", color=INK2, ha="left", fontsize=9, rotation=0)
    for r, c in zip(by[p], shades):
        y = np.array(r["median"]) * r["lambda"]
        ye = np.array(r["median_se"]) * r["lambda"]
        ax.errorbar(L, y, yerr=ye, color=c, linewidth=2, marker="o", markersize=6, elinewidth=1,
                    markeredgecolor="white", markeredgewidth=1, label=f"$10^{{-{r['k']:g}}}$")
    ax.legend(title="r_t − r", frameon=False, fontsize=8, title_fontsize=8,
              labelcolor=INK2, loc="lower right", ncol=2)
    ax.set_xlim(7, 29)
    ax.set_ylim(0, 37)
    ax.set_title(f"Period-{p} window", color=INK, fontsize=11, loc="left")
    ax.set_xlabel(r"ln($\varepsilon/\delta_0$)  (smaller initial error $\rightarrow$)")
axes[0].set_ylabel("median horizon × λ  (Lyapunov times)")
fig.text(0.01, 0.985, "Near the window, large initial errors are predictable for longer than the formula says",
         color=INK, fontsize=12, va="top")
fig.text(0.01, 0.93, "Points: median of 2000 pairs ± bootstrap standard error. Legend: distance below the window edge. Dashed: T_p = ln(ε/δ₀)/λ.",
         color=INK2, fontsize=9, va="top")
fig.tight_layout(rect=(0, 0, 1, 0.9))
fig.savefig("fig_horizon_vs_error.png", dpi=200)
plt.close(fig)

# ---- Figure 2: laminar length and horizon floor vs distance, log-log ----
fig, ax = plt.subplots(figsize=(7.5, 5))
style(ax)
for p in (3, 5):
    d = np.array([10.0 ** -r["k"] for r in by[p]])
    ell = np.array([r["laminar"] for r in by[p]])
    ell_se = np.array([r["laminar_se"] for r in by[p]])
    T5 = np.array([r["median"][0] for r in by[p]])
    T5_se = np.array([r["median_se"][0] for r in by[p]])
    ax.errorbar(d, ell, yerr=ell_se, color=COL[p], linewidth=2, marker="o", markersize=7,
                markeredgecolor="white", label=f"period {p}: mean laminar length")
    ax.errorbar(d, T5, yerr=T5_se, color=COL[p], linewidth=1.2, linestyle=":", marker="s", markersize=6,
                markeredgecolor="white", label=f"period {p}: median horizon, δ₀ = 10⁻⁵")
ax.set_xscale("log")
ax.set_yscale("log")
dref = np.array([10 ** -6.5, 1e-4])
ax.loglog(dref, 60 * (dref / 1e-4) ** -0.5, color=INK2, linestyle="--", linewidth=1)
ax.text(3e-5, 60 * (3e-5 / 1e-4) ** -0.5 * 1.12, "slope −1/2", color=INK2, fontsize=9, ha="right")
ax.invert_xaxis()
ax.set_xlabel("distance below the window edge, r_t − r")
ax.set_ylabel("iterations")
ax.legend(frameon=False, fontsize=8.5, labelcolor=INK2, loc="upper left")
ax.set_title("The horizon floor grows with the laminar phases, as (r_t − r)^(−1/2)",
             color=INK, fontsize=12, loc="left")
fig.tight_layout()
fig.savefig("fig_laminar_scaling.png", dpi=200)
plt.close(fig)

# ---- Figure 3: ratio to formula vs rescaled error x ----
fig, ax = plt.subplots(figsize=(7.5, 4.8))
style(ax)
ax.axhline(1, color=INK2, linestyle="--", linewidth=1.2)
ax.axvline(1, color=AXIS, linewidth=1)
ax.text(2.7, 1.04, "formula", color=INK2, fontsize=9, ha="right")
for p, shades in ((3, BLUES), (5, ORANGES)):
    for r, c in zip(by[p], shades):
        L = np.log(eps / np.array(r["d0"]))
        x = L / (r["lambda"] * r["laminar"])
        ratio = np.array(r["median"]) / (L / r["lambda"])
        rerr = np.array(r["median_se"]) / (L / r["lambda"])
        ax.errorbar(x, ratio, yerr=rerr, color=c, linewidth=1.5, marker="o", markersize=6, elinewidth=1,
                    markeredgecolor="white", label=f"p{p}, $10^{{-{r['k']:g}}}$")
ax.set_xlabel("x = ln(ε/δ₀) / (λ × mean laminar length)")
ax.set_ylabel("median horizon ÷ formula")
ax.legend(frameon=False, fontsize=8, labelcolor=INK2, ncol=2, title="window, r_t − r", title_fontsize=8)
ax.set_title("The shortfall grows as x falls, but x does not line up the two windows",
             color=INK, fontsize=12, loc="left")
fig.tight_layout()
fig.savefig("fig_ratio_vs_x.png", dpi=200)
plt.close(fig)
print("saved")

for p in (3, 5):
    d = np.log10([10.0 ** -r["k"] for r in by[p]])
    print(p, "laminar slope", round(np.polyfit(d, np.log10([r["laminar"] for r in by[p]]), 1)[0], 3),
          "lambda slope", round(np.polyfit(d, np.log10([r["lambda"] for r in by[p]]), 1)[0], 3),
          "lam*ell", [round(r["lambda"] * r["laminar"], 1) for r in by[p]])
