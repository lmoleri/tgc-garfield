#!/usr/bin/env python3
"""Plot electron_arrival output: drift-time distribution and arrival time vs start distance.

  plot_arrival.py results/arrival_2000V/arrival.csv --out results/arrival_2000V [--title ...]
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#1f1f1f", "#6b6b6b", "#e6e6e6"


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


ap = argparse.ArgumentParser()
ap.add_argument("csv")
ap.add_argument("--out", required=True)
ap.add_argument("--title", default="Ar:CO2 70:30, 2000 V: electrons started in the wire plane, d uniform")
a = ap.parse_args()
d = pd.read_csv(a.csv).dropna(subset=["t_ns"])
t, x = d.t_ns.to_numpy(), d.d_mm.to_numpy()
q = np.percentile(t, [1, 5, 15.87, 50, 84.13, 95, 99])

# per-distance profile (0.025 mm bins)
eb = np.arange(np.floor(x.min() * 40) / 40, x.max() + 0.025, 0.025)
c = 0.5 * (eb[1:] + eb[:-1])
ix = np.digitize(x, eb) - 1
prof = np.array([np.percentile(t[ix == i], [15.87, 50, 84.13]) if np.sum(ix == i) > 20
                 else [np.nan] * 3 for i in range(len(c))])
mean = np.array([t[ix == i].mean() if np.sum(ix == i) > 20 else np.nan for i in range(len(c))])
rms = np.array([t[ix == i].std() if np.sum(ix == i) > 20 else np.nan for i in range(len(c))])

fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
bins = np.arange(0, t.max() + 0.1, 0.1)
ax[0].hist(t, bins=bins, histtype="stepfilled", color=BLUE, alpha=0.85)
ax[0].set_xlabel("arrival time at the wire [ns]", color=INK)
ax[0].set_ylabel("electrons / 0.1 ns", color=INK)
ax[0].set_title(f"N = {len(t)}; median {q[3]:.2f} ns, 5–95 % {q[1]:.2f}–{q[5]:.2f} ns", color=INK, fontsize=10)
ax[1].hist(t, bins=bins, histtype="step", color=BLUE, lw=1.5)
ax[1].set_yscale("log")
ax[1].set_xlabel("arrival time at the wire [ns]", color=INK)
ax[1].set_title("log scale", color=INK, fontsize=10)
sel = np.random.default_rng(0).choice(len(t), min(len(t), 15000), replace=False)
ax[2].scatter(x[sel], t[sel], s=1, color=BLUE, alpha=0.25, lw=0)
ax[2].plot(c, prof[:, 1], color=ORANGE, lw=2, label="median")
ax[2].fill_between(c, prof[:, 0], prof[:, 2], color=ORANGE, alpha=0.25, lw=0, label="central 68 %")
ax[2].set_xlabel("start distance from wire centre [mm]", color=INK)
ax[2].set_ylabel("arrival time [ns]", color=INK)
ax[2].set_title("arrival time vs start distance", color=INK, fontsize=10)
ax[2].legend(frameon=False, fontsize=9)
for k in ax:
    style(k)
fig.suptitle(a.title, color=INK)
fig.tight_layout()
out = Path(a.out)
fig.savefig(out / "arrival_time.png", dpi=150)
pd.DataFrame({"d_mm": c, "t_mean_ns": mean, "t_rms_ns": rms, "t_q16_ns": prof[:, 0],
              "t_median_ns": prof[:, 1], "t_q84_ns": prof[:, 2]}).to_csv(
    out / "arrival_vs_distance.csv", index=False, float_format="%.4g")
print("quantiles 1,5,16,50,84,95,99 %:", np.round(q, 3), " mean", t.mean().round(3), "rms", t.std().round(3))
for dd in (0.1, 0.3, 0.5, 0.7, 0.85):
    i = np.argmin(abs(c - dd)); print(f"d={c[i]:.3f}: median {prof[i,1]:.2f} ns, rms {rms[i]:.3f} ns")
