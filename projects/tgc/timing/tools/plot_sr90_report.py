#!/usr/bin/env python3
"""Figures for the Sr-90 part of the timing report (timing_report_v2.tex).

  plot_sr90_report.py --out results/report_figs_sr90

Reads (all produced earlier, see the report appendix):
  results/beta/tracks_sr90.csv                       beta source MC output
  results/sr90_stage3/beta_wander_scale/{sim_events,data_events}.csv
  results/sr90_stage3/beta_scale/sim_events.csv      same, old noise model (quiet frames + drift)
  results/sr90_events/noise_structure.npz            baseline structure function
and copies the existing comparison / event-display / arrival figures next to the new ones.
"""
import argparse
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

B, O, G, Y, P, INK, INK2, GRID = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#1f1f1f", "#6b6b6b", "#e6e6e6"


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
a = ap.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
R = Path("results")

# 1. beta source: energy and angles of accepted betas at the gas entry
tk = pd.read_csv(R / "beta/tracks_sr90.csv")
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
ax[0].hist(tk.T_MeV, bins=40, color=B)
ax[0].set_xlabel("kinetic energy at gas entry [MeV]")
ax[0].set_ylabel("betas")
th = np.degrees(np.arccos(tk.dy))
thx = np.degrees(np.arctan2(tk.dx, tk.dy))
ax[1].hist(th, bins=np.arange(0, 75, 2.5), histtype="step", lw=1.8, color=B, label="polar angle to the normal")
ax[1].hist(np.abs(thx), bins=np.arange(0, 75, 2.5), histtype="step", lw=1.8, color=O,
           label="|projected angle| across the wires")
ax[1].set_xlabel("angle [deg]")
ax[1].legend(frameon=False, fontsize=8)
for x in ax:
    style(x)
fig.suptitle(f"Sr-90/Y-90 betas firing both scintillators (N = {len(tk)}, all Y-90)", color=INK, fontsize=11)
fig.tight_layout()
fig.savefig(out / "beta_source.png", dpi=150)
plt.close(fig)

# 2. baseline structure function
z = np.load(R / "sr90_events/noise_structure.npz")
tau = z["tau"]
fig, ax = plt.subplots(figsize=(6.5, 4))
ax.plot(tau, np.sqrt(z["S_data"]) * 1e3, color=INK, lw=2, label="all events, before the trigger")
ax.plot(tau, np.sqrt(z["S_quiet"]) * 1e3, color=G, lw=2, label="104 quiet frames (old noise model)")
tc, sg = float(z["tau_c"]), float(z["sigma"])
ou = 2 * sg**2 * (1 - np.exp(-tau / tc)) + z["S_quiet"]
ax.plot(tau, np.sqrt(ou) * 1e3, color=B, lw=1.6, ls="--",
        label=f"quiet + Ornstein-Uhlenbeck ({sg * 1e3:.0f} mV, {tc / 1e3:.1f} us)")
ax.set_xlabel("time lag [ns]")
ax.set_ylabel("rms baseline change [mV, reference gain]")
ax.legend(frameon=False, fontsize=8)
style(ax)
fig.tight_layout()
fig.savefig(out / "baseline_wander.png", dpi=150)
plt.close(fig)

# 3. time walk and spread per amplitude bin: data vs the two noise models
d = pd.read_csv(R / "sr90_stage3/beta_wander_scale/data_events.csv")
d = d[np.isfinite(d.delta_t)]
sw = pd.read_csv(R / "sr90_stage3/beta_wander_scale/sim_events.csv").query("detected")
so = pd.read_csv(R / "sr90_stage3/beta_scale/sim_events.csv").query("detected")
eb = np.quantile(d.amp, np.linspace(0, 1, 11))
c = np.sqrt(eb[:-1] * eb[1:]) * 1e3
s68 = lambda x: 0.5 * np.subtract(*np.percentile(x, [84.135, 15.865]))
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
for df, lab, col, ls in [(d, "Sr-90 data", INK, "-"), (so, "sim, quiet-frame noise + drift", G, "--"),
                         (sw, "sim, measured baseline wander", B, "-")]:
    med = [np.median(df.delta_t[(df.amp >= lo) & (df.amp < hi)]) for lo, hi in zip(eb[:-1], eb[1:])]
    spr = [s68(df.delta_t[(df.amp >= lo) & (df.amp < hi)]) for lo, hi in zip(eb[:-1], eb[1:])]
    ax[0].plot(c, med, "o" + ls, color=col, label=lab, ms=4)
    ax[1].plot(c, spr, "o" + ls, color=col, label=lab, ms=4)
ax[0].set_ylabel("median Δt [ns]")
ax[1].set_ylabel("σ68 of Δt in the bin [ns]")
for x in ax:
    x.set_xscale("log")
    x.set_xlabel("wire pulse maximum [mV, reference gain]")
    style(x)
ax[1].legend(frameon=False, fontsize=8)
fig.suptitle("Time walk (left) and spread at fixed pulse height (right), deciles of the data amplitude",
             color=INK, fontsize=11)
fig.tight_layout()
fig.savefig(out / "walk_and_spread.png", dpi=150)
plt.close(fig)

# copies of figures made by the earlier tools
for src, dst in [
    (R / "arrival_2000V/arrival_time.png", "arrival_time.png"),
    (R / "sr90_2000V_stage1/compare/compare_t10_rise0.png", "stage1_frac10_compare.png"),
    (R / "sr90_stage3/beta_wander_scale/compare/compare_delta_t_luca.png", "final_compare.png"),
    (R / "sr90_events/events_early.png", "events_early.png"),
    (R / "sr90_events/events_late.png", "events_late.png"),
    (R / "sr90_events/precursor.png", "precursor.png"),
    (R / "sr90_stage3/early_fraction.png", "early_fraction.png"),
]:
    shutil.copy(src, out / dst)
print("Wrote", out)
