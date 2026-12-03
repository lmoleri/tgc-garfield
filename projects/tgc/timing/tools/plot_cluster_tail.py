#!/usr/bin/env python3
"""Show where the late tail of the TGC time distributions comes from.

Needs a tgc_timing run that stores r_closest_cluster_mm / r_first_electron_mm
(added 2026-12-03). Usage:
  plot_cluster_tail.py results/<run>/timing.root [--out DIR]

Plots
  tail_vs_cluster_distance.png  t_first vs start distance of the first-arriving electron
                                (one panel per track distance d).
  tail_split_by_cluster.png     time distributions split by how far the closest cluster
                                lies beyond the track's closest approach (dr = r_cl - d).
  cfd_delay_vs_gain.png         CFD time - t_first vs gain of the first electron / <G>.
Prints a table: per d, the fraction of tail events (t > mode + 2*sigma68 of the
dr < 0.05 mm core) that have dr >= 0.05 mm.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import uproot

S = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
DR_CUT = 0.05  # mm


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def sigma68(x):
    lo, hi = np.percentile(x, [15.865, 84.135])
    return 0.5 * (hi - lo)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--out")
    a = ap.parse_args()
    root = Path(a.root)
    out = Path(a.out) if a.out else root.parent
    f = uproot.open(root)
    ev = f["events"].arrays(library="np")
    d = ev["distance_mm"]
    tf = ev["t_first"]
    tc = np.array([x[0] for x in ev["t_cfd"]])
    rcl = ev["r_closest_cluster_mm"]
    rfe = ev["r_first_electron_mm"]
    dists = np.unique(d)

    # 1. t_first vs start distance of the first-arriving electron.
    fig, axs = plt.subplots(2, 5, figsize=(16, 6), squeeze=False)
    for ax, dist in zip(axs.flat, dists):
        m = (d == dist) & np.isfinite(tf) & np.isfinite(rfe)
        ax.scatter(rfe[m], tf[m], s=3, color=S[0], alpha=0.35, lw=0)
        ax.axvline(dist, color=INK2, lw=1, ls="--")
        style(ax)
        ax.set_title(f"track at d = {dist:.1f} mm", fontsize=9, color=INK)
        ax.set_xlim(0, 1.6)
        ax.set_ylim(0, np.percentile(tf[m], 99.5) * 1.05)
    for ax in axs[1]:
        ax.set_xlabel("start distance of first-arriving electron to wire [mm]", fontsize=8,
                      color=INK)
    for ax in axs[:, 0]:
        ax.set_ylabel("t_first [ns]", color=INK)
    fig.suptitle("First-electron time vs where that electron started (dashed: track's closest "
                 "approach d)", color=INK)
    fig.tight_layout()
    fig.savefig(out / "tail_vs_cluster_distance.png", dpi=150)
    plt.close(fig)

    # 2. Time distributions split by dr = r_closest_cluster - d.
    sel = [0.0, 0.3, 0.6, 0.9]
    fig, axs = plt.subplots(2, 4, figsize=(15, 6), squeeze=False)
    print(f"{'d[mm]':>6} {'f(dr>=%.2f)' % DR_CUT:>12} {'tail frac':>10} "
          f"{'tail with dr>=cut':>18}  (t_first)")
    for j, dist in enumerate(dists):
        m = (d == dist) & np.isfinite(tf) & np.isfinite(rcl)
        dr = rcl[m] - dist
        core = dr < DR_CUT
        # tail definition from the core sub-sample
        mode = np.median(tf[m][core])
        cut = mode + 2. * sigma68(tf[m][core])
        tail = tf[m] > cut
        print(f"{dist:6.1f} {np.mean(~core):12.2f} {np.mean(tail):10.2f} "
              f"{np.mean(~core[tail]) if tail.any() else np.nan:18.2f}")
        if np.round(dist, 3) not in sel:
            continue
        col = sel.index(np.round(dist, 3))
        for row, (t, lab) in enumerate(((tf, "first electron"), (tc, "CFD raw current"))):
            ax = axs[row, col]
            x = t[m]
            bins = np.linspace(0, np.percentile(x, 99) * 1.1, 45)
            ax.hist([x[core], x[~core]], bins=bins, stacked=True, color=[S[0], S[1]],
                    label=[f"closest cluster within {DR_CUT * 1000:.0f} µm of d",
                           f"closest cluster > {DR_CUT * 1000:.0f} µm beyond d"],
                    edgecolor="white", linewidth=0.3)
            style(ax)
            ax.set_title(f"d = {dist:.1f} mm, {lab}", fontsize=9, color=INK)
            ax.set_xlabel("t [ns]", fontsize=8, color=INK2)
    axs[0, 0].legend(frameon=False, fontsize=7)
    fig.suptitle("Late tail = events whose closest cluster is not at the track's closest "
                 "approach", color=INK)
    fig.tight_layout()
    fig.savefig(out / "tail_split_by_cluster.png", dpi=150)
    plt.close(fig)

    # 3. CFD delay vs gain of the first electron.
    g1 = []
    for t, g in zip(ev["arrival_t"], ev["arrival_gain"]):
        g1.append(g[np.argmin(t)] if len(t) else np.nan)
    g1 = np.array(g1)
    gmean = np.nanmean(np.concatenate(ev["arrival_gain"]))
    m = np.isfinite(tc) & np.isfinite(tf)
    fig, ax = plt.subplots(figsize=(6.5, 4.4))
    ax.scatter(g1[m] / gmean, (tc - tf)[m], s=3, color=S[0], alpha=0.25, lw=0)
    edges = np.linspace(0, 4, 17)
    c = 0.5 * (edges[1:] + edges[:-1])
    med = [np.median((tc - tf)[m][(g1[m] / gmean >= lo) & (g1[m] / gmean < hi)])
           for lo, hi in zip(edges[:-1], edges[1:])]
    ax.plot(c, med, color=S[1], lw=2, marker="o", ms=4, label="median")
    style(ax)
    ax.set_xlim(0, 4)
    ax.set_ylim(-0.5, np.percentile((tc - tf)[m], 98))
    ax.set_xlabel("gain of first-arriving electron / mean gain", color=INK)
    ax.set_ylabel("t_CFD(raw) - t_first [ns]", color=INK)
    ax.set_title("Small first avalanche -> CFD fires on a later electron", color=INK)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "cfd_delay_vs_gain.png", dpi=150)
    plt.close(fig)
    print(f"Wrote plots to {out}")


if __name__ == "__main__":
    main()
