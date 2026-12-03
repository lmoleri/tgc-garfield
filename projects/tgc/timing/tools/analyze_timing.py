#!/usr/bin/env python3
"""Analyze tgc_timing output: time resolution vs track distance from the wire.

Usage (miniforge python, needs uproot/matplotlib):
  analyze_timing.py results/<run>/timing.root [--data ref.csv] [--out DIR]

Per distance and per timing estimator (t_first, CFD on raw current, CFD after each
low-pass filter) it reports:
  mean      mean time [ns]
  rms       standard deviation [ns]          (sensitive to tails)
  sigma68   half-width of the central 68 % interval [ns]  (robust core width)
  *_err     bootstrap standard errors
Writes summary.csv and PNG plots next to the ROOT file (or --out).

--data: optional reference CSV with columns distance_mm, sigma_ns[, sigma_err_ns][, label]
         overlaid on the resolution plot.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import uproot

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def sigma68(x):
    lo, hi = np.percentile(x, [15.865, 84.135])
    return 0.5 * (hi - lo)


def boot(x, f, n=300, rng=np.random.default_rng(1)):
    if len(x) < 3:
        return np.nan
    return float(np.std([f(rng.choice(x, len(x))) for _ in range(n)]))


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--data", help="reference CSV: distance_mm,sigma_ns[,sigma_err_ns][,label]")
    ap.add_argument("--out")
    a = ap.parse_args()
    root = Path(a.root)
    out = Path(a.out) if a.out else root.parent
    out.mkdir(parents=True, exist_ok=True)

    f = uproot.open(root)
    ev = f["events"].arrays(library="np")
    meta = f["meta"].arrays(library="np")
    taus = list(meta["lowpass_tau_ns"][0])
    frac = float(meta["cfd_fraction"][0])

    d = ev["distance_mm"]
    tcfd = np.stack(ev["t_cfd"])  # (n_events, n_shapes)
    est = {"first electron": ev["t_first"]}
    for i, tau in enumerate(taus):
        est["CFD raw current" if tau <= 0 else f"CFD, low-pass {tau:g} ns"] = tcfd[:, i]

    rows = []
    for dist in np.unique(d):
        m = d == dist
        row = {"distance_mm": dist, "n_events": int(m.sum()),
               "n_electrons_mean": ev["n_electrons"][m].mean(),
               "n_arrived_mean": ev["n_arrived"][m].mean()}
        for name, t in est.items():
            x = t[m]
            x = x[np.isfinite(x)]
            key = name.replace(" ", "_").replace(",", "")
            row[f"{key}_n"] = len(x)
            row[f"{key}_mean"] = x.mean() if len(x) else np.nan
            row[f"{key}_rms"] = x.std() if len(x) else np.nan
            row[f"{key}_rms_err"] = boot(x, np.std)
            row[f"{key}_sigma68"] = sigma68(x) if len(x) else np.nan
            row[f"{key}_sigma68_err"] = boot(x, sigma68)
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(out / "summary.csv", index=False, float_format="%.4g")

    names = list(est)
    keys = [n.replace(" ", "_").replace(",", "") for n in names]
    n_ev = int(df["n_events"].median())

    # Resolution vs distance: sigma68 (solid) and rms (dashed), one color per estimator.
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.6), sharey=False)
    for ax, stat, lab in ((axs[0], "sigma68", "σ68  (central-68 % half width)"),
                          (axs[1], "rms", "RMS")):
        for i, (n, k) in enumerate(zip(names, keys)):
            ax.errorbar(df.distance_mm, df[f"{k}_{stat}"], yerr=df[f"{k}_{stat}_err"],
                        color=SERIES[i], lw=2, marker="o", ms=5, capsize=0, label=n)
            if stat == "sigma68": ax.annotate(n, (df.distance_mm.iloc[-1], df[f"{k}_{stat}"].iloc[-1]),
                        xytext=(6, 0), textcoords="offset points", va="center",
                        fontsize=8, color=INK2)
        if a.data and stat == "sigma68":
            ref = pd.read_csv(a.data)
            ax.errorbar(ref.distance_mm, ref.sigma_ns,
                        yerr=ref.get("sigma_err_ns"), color=INK, marker="s", ms=6,
                        lw=0, elinewidth=1.5, label=str(ref.get("label", pd.Series(["data"]))[0]))
        style(ax)
        ax.set_xlabel("track distance from wire [mm]", color=INK)
        ax.set_ylabel(f"time resolution, {lab} [ns]", color=INK)
        ax.set_xlim(-0.05, 1.2)
        ax.set_ylim(bottom=0)
    axs[0].legend(frameon=False, fontsize=8, loc="upper left")
    axs[1].legend(frameon=False, fontsize=8, loc="upper right")
    axs[1].set_xlim(-0.05, 0.95)
    fig.suptitle(f"TGC time resolution vs track position ({n_ev} events/point, CFD f = {frac:g})",
                 color=INK)
    fig.tight_layout()
    fig.savefig(out / "resolution_vs_distance.png", dpi=160)
    plt.close(fig)

    # Mean time vs distance.
    fig, ax = plt.subplots(figsize=(6.5, 4.4))
    for i, (n, k) in enumerate(zip(names, keys)):
        ax.plot(df.distance_mm, df[f"{k}_mean"], color=SERIES[i], lw=2, marker="o", ms=5, label=n)
    style(ax)
    ax.set_xlabel("track distance from wire [mm]", color=INK)
    ax.set_ylabel("mean time after muon crossing [ns]", color=INK)
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("Mean signal time vs track position", color=INK)
    fig.tight_layout()
    fig.savefig(out / "mean_time_vs_distance.png", dpi=160)
    plt.close(fig)

    # Time distributions per distance (CFD raw + first electron).
    dists = np.unique(d)
    nc = 5
    nr = int(np.ceil(len(dists) / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(3.0 * nc, 2.5 * nr), squeeze=False)
    for ax, dist in zip(axs.flat, dists):
        m = d == dist
        allx = np.concatenate([est[names[0]][m], est[names[1]][m]])
        allx = allx[np.isfinite(allx)]
        bins = np.linspace(0, max(5., np.percentile(allx, 99) * 1.1), 40)
        for i in (0, 1):
            x = est[names[i]][m]
            ax.hist(x[np.isfinite(x)], bins=bins, histtype="step", lw=1.6, color=SERIES[i],
                    label=names[i])
        style(ax)
        ax.set_title(f"d = {dist:.1f} mm", fontsize=9, color=INK)
        ax.set_xlabel("t [ns]", fontsize=8, color=INK2)
    for ax in list(axs.flat)[len(dists):]:
        ax.axis("off")
    axs[0, 0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "time_distributions.png", dpi=140)
    plt.close(fig)

    # Example waveforms + single-avalanche template.
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
    wd = f["waveforms"]
    picks = [k for k in wd.keys(cycle=False) if k.endswith("_ev0_lp0")]
    for i, k in enumerate(sorted(picks)[:: max(1, len(picks) // 4)][:4]):
        h = wd[k]
        vals, edges = h.to_numpy()
        c = 0.5 * (edges[1:] + edges[:-1])
        dist = int(k.split("_")[1][1:]) / 1000.
        axs[0].plot(c, vals / vals.max(), color=SERIES[i], lw=1.2, label=f"d = {dist:.1f} mm")
    style(axs[0])
    axs[0].set_xlim(0, 60)
    axs[0].set_xlabel("t [ns]", color=INK)
    axs[0].set_ylabel("anode current / peak (raw, 50 ps bins)", color=INK)
    axs[0].set_title("Example events (event 0 per distance)", color=INK)
    axs[0].legend(frameon=False, fontsize=8)
    td = f["templates"]
    for i, k in enumerate(td.keys(cycle=False)):
        x, y = td[k].values()
        axs[1].plot(x, y, color=SERIES[i], lw=1.5, label=k.split(";")[0])
    style(axs[1])
    axs[1].set_xscale("symlog", linthresh=1)
    axs[1].set_xlabel("t after avalanche [ns]", color=INK)
    axs[1].set_ylabel("cumulative induced charge per unit gain [e]", color=INK)
    axs[1].set_title("Single-avalanche template (electrons + ion)", color=INK)
    axs[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "waveforms_and_template.png", dpi=150)
    plt.close(fig)

    cols = ["distance_mm", "n_events", "n_arrived_mean"] + [f"{k}_sigma68" for k in keys]
    print(df[cols].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"Wrote {out}/summary.csv and plots")


if __name__ == "__main__":
    main()
