#!/usr/bin/env python3
"""Extra figures for docs/timing_report.tex.

  plot_report_extras.py --main results/scan_2000ev_clusters --r100 results/scan_100ev \
      --ref results/scan_2000ev --bin10 results/check_bin10ps --out results/report_figs

Writes
  event_shaping.png    one event (d = 0.6 mm): raw current vs the low-pass copies, CFD times marked
  stat_and_bin.png     sigma68 for 100 vs 2000 events/point, and 50 ps vs 10 ps bins
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import uproot

S = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


ap = argparse.ArgumentParser()
ap.add_argument("--main", required=True)
ap.add_argument("--r100", required=True)
ap.add_argument("--ref", required=True)
ap.add_argument("--bin10", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--dist", default="600")
ap.add_argument("--event", default="1")
a = ap.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)

f = uproot.open(Path(a.main) / "timing.root")
taus = list(f["meta"].arrays(library="np")["lowpass_tau_ns"][0])
fig, axs = plt.subplots(1, 2, figsize=(12, 4.3))
for i, tau in enumerate(taus):
    h = f[f"waveforms/wf_d{a.dist}_ev{a.event}_lp{i}"]
    y, e = h.to_numpy()
    c = 0.5 * (e[1:] + e[:-1])
    tcfd = float(h.title.split("t_cfd=")[1].split(" ")[0])
    lab = "raw (50 ps bins)" if tau <= 0 else f"low-pass {tau:g} ns"
    for ax in axs:
        ax.plot(c, y / y.max(), color=S[i], lw=1.3, label=f"{lab}: t_CFD = {tcfd:.2f} ns")
        ax.axvline(tcfd, color=S[i], lw=1, ls=":")
for ax in axs:
    ax.axhline(0.2, color=INK2, lw=0.8, ls="--")
    style(ax)
    ax.set_xlabel("t [ns]", color=INK)
axs[0].set_xlim(0, 60)
axs[0].set_ylabel("anode current / own peak", color=INK)
axs[0].set_title(f"One event at d = {int(a.dist) / 1000:.1f} mm", color=INK)
axs[1].set_xlim(4, 14)
axs[1].set_title("Zoom on the leading edge (dashed: 20 % CFD level)", color=INK)
axs[1].legend(frameon=False, fontsize=8, loc="upper right")
fig.tight_layout()
fig.savefig(out / "event_shaping.png", dpi=160)
plt.close(fig)

m, r100 = pd.read_csv(Path(a.main) / "summary.csv"), pd.read_csv(Path(a.r100) / "summary.csv")
ref, b10 = pd.read_csv(Path(a.ref) / "summary.csv"), pd.read_csv(Path(a.bin10) / "summary.csv")
fig, axs = plt.subplots(1, 2, figsize=(12, 4.3))
for i, (k, n) in enumerate((("first_electron", "first electron"),
                            ("CFD_raw_current", "CFD raw current"),
                            ("CFD_low-pass_2_ns", "CFD, low-pass 2 ns"))):
    axs[0].errorbar(m.distance_mm, m[f"{k}_sigma68"], yerr=m[f"{k}_sigma68_err"], color=S[i],
                    lw=2, marker="o", ms=4, label=f"{n}, 2000 ev/pt")
    axs[0].errorbar(r100.distance_mm + 0.015, r100[f"{k}_sigma68"], yerr=r100[f"{k}_sigma68_err"],
                    color=S[i], lw=0, elinewidth=1.2, marker="s", ms=5, mfc="white",
                    label=f"{n}, 100 ev/pt")
for i, (k, n) in enumerate((("CFD_raw_current", "CFD raw current"),
                            ("CFD_low-pass_0.5_ns", "CFD, low-pass 0.5 ns"))):
    axs[1].errorbar(ref.distance_mm, ref[f"{k}_sigma68"], yerr=ref[f"{k}_sigma68_err"],
                    color=S[i + 1], lw=2, marker="o", ms=4, label=f"{n}, 50 ps bins")
    axs[1].errorbar(b10.distance_mm + 0.015, b10[f"{k}_sigma68"], yerr=b10[f"{k}_sigma68_err"],
                    color=S[i + 1], lw=0, elinewidth=1.2, marker="s", ms=5, mfc="white",
                    label=f"{n}, 10 ps bins")
for ax, t in zip(axs, ("Statistics: 100 vs 2000 events per point",
                       "Bin size (same events): 50 ps vs 10 ps")):
    style(ax)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("track distance from wire [mm]", color=INK)
    ax.set_ylabel("σ68 [ns]", color=INK)
    ax.set_title(t, color=INK)
    ax.legend(frameon=False, fontsize=7.5)
fig.tight_layout()
fig.savefig(out / "stat_and_bin.png", dpi=160)
plt.close(fig)
print("Wrote", out)
