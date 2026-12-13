#!/usr/bin/env python3
"""Compare simulated TGC time distributions with the measured Sr-90 delta_t data.

  compare_data.py --data data/sr90_delta_t_2000V.csv \
      --sim results/<run>/offline.npz --est t10_rise0,t_cfd_raw [--est-labels ...] \
      --out results/<run>/compare [--boot 200] [--sci-sigma-ns 0.28]

The absolute offset of the data is unknown, so each simulated estimator is first shifted
by a fitted offset t0. That offset minimizes the binned Poisson deviance (G-test) on
2 ns bins from -20 to 200 ns. Then the shapes are compared.

- Uniform illumination: the scan points are equally spaced in d over 0..half pitch.
  The endpoints count half (trapezoid), done by dropping half of their events at
  random.
- Reference time: Gaussian smearing with --sci-sigma-ns. 0.28 ns is half of the
  measured sigma(t_sci1 - t_sci2) = 0.567 ns, i.e. the sigma of the mean of two equal,
  independent counters.
- Metrics: median, sigma68, 10-90 % width, rising edge (q50 - q05), tail fractions
  P(t > median + 20/50/100 ns), early fraction P(t < median - 15 ns). Data errors come
  from a bootstrap.
- Tests: the G-test deviance per bin, two-sample Anderson-Darling and
  Kolmogorov-Smirnov. P-values come from a parametric bootstrap: pseudo-datasets of the
  data size drawn from the simulation, with t0 refitted each time.
Writes compare_<est>.png (overlay, log overlay and Q-Q) and compare_summary.csv.
"""
from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", message=".*p-value.*")
S = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
EDGES = np.arange(-20.0, 200.0 + 1e-9, 2.0)


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def ad2(x, y):
    """Two-sample Anderson-Darling statistic A2 (Scholz & Stephens 1987, continuous form)."""
    z = np.sort(np.concatenate([x, y]))[:-1]
    N = len(z) + 1
    j = np.arange(1, N)
    tot = 0.0
    for s in (x, y):
        n = len(s)
        m = np.searchsorted(np.sort(s), z, side="right")
        tot += np.sum((N * m - j * n) ** 2 / (j * (N - j))) / n
    return tot / N


def ks2(x, y):
    """Two-sample Kolmogorov-Smirnov statistic D."""
    xs, ys = np.sort(x), np.sort(y)
    z = np.concatenate([xs, ys])
    return np.max(np.abs(np.searchsorted(xs, z, side="right") / len(xs)
                         - np.searchsorted(ys, z, side="right") / len(ys)))


def metrics(x):
    q = np.percentile(x, [5, 10, 15.865, 50, 84.135, 90])
    med = q[3]
    return {"median": med, "sigma68": 0.5 * (q[4] - q[2]), "w10_90": q[5] - q[1],
            "rise_q05_q50": med - q[0],
            "tail_gt_med+20": np.mean(x > med + 20), "tail_gt_med+50": np.mean(x > med + 50),
            "tail_gt_med+100": np.mean(x > med + 100), "early_lt_med-15": np.mean(x < med - 15)}


def deviance(data_counts, sim, t0, n_data):
    """Poisson deviance of data vs the shifted sim shape, normalized to the data count."""
    h, _ = np.histogram(sim + t0, bins=EDGES)
    mu = h / max(h.sum(), 1) * n_data
    mu = np.maximum(mu, 1e-3)  # floor: sim has no events in that bin
    d = data_counts
    with np.errstate(divide="ignore", invalid="ignore"):
        term = np.where(d > 0, d * np.log(d / mu), 0.0)
    return 2.0 * np.sum(mu - d + term)


def fit_t0(data, sim):
    dc, _ = np.histogram(data, bins=EDGES)
    n = len(data)
    t0_guess = np.median(data) - np.median(sim)
    grid = t0_guess + np.arange(-40, 40.01, 0.5)
    dv = [deviance(dc, sim, t, n) for t in grid]
    tb = grid[int(np.argmin(dv))]
    fine = tb + np.arange(-0.6, 0.61, 0.05)
    dv = [deviance(dc, sim, t, n) for t in fine]
    i = int(np.argmin(dv))
    return fine[i], dv[i]


def uniform_sample(dist, x, rng):
    """Drop half of the events at the endpoints of the distance grid (trapezoid)."""
    ok = np.isfinite(x)
    ends = (dist == dist.min()) | (dist == dist.max())
    keep = ok & (~ends | (rng.random(len(x)) < 0.5))
    return x[keep]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--sim", required=True)
    ap.add_argument("--est", required=True, help="comma list of estimator keys in the npz")
    ap.add_argument("--est-labels", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--boot", type=int, default=200)
    ap.add_argument("--sci-sigma-ns", type=float, default=0.28)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)

    data = pd.read_csv(a.data).iloc[:, 0].to_numpy(float)
    data = data[np.isfinite(data)]
    nd = len(data)
    z = np.load(a.sim)
    ests = a.est.split(",")
    labels = a.est_labels.split(",") if a.est_labels else ests

    rows = []
    md = metrics(data)
    bmd = pd.DataFrame([metrics(rng.choice(data, nd)) for _ in range(300)]).std()
    rows.append({"sample": "data", "n": nd, "t0_ns": np.nan, "deviance": np.nan, "ndf": np.nan,
                 "AD": np.nan, "p_AD_boot": np.nan, "KS": np.nan, "p_KS_boot": np.nan,
                 **md, **{f"{k}_err": v for k, v in bmd.items()}})

    for est, lab in zip(ests, labels):
        sim = uniform_sample(z["distance_mm"], z[est], rng)
        sim = sim + rng.normal(0, a.sci_sigma_ns, len(sim))
        t0, dev = fit_t0(data, sim)
        ss = sim + t0
        ad = ad2(data, ss)
        ks = ks2(data, ss)
        # parametric bootstrap of the null distribution (t0 refitted each time)
        nb_ad, nb_ks, nb_dev = [], [], []
        for _ in range(a.boot):
            pseudo = rng.choice(sim, nd) + t0
            t0b, devb = fit_t0(pseudo, sim)
            sb = sim + t0b
            nb_ad.append(ad2(pseudo, sb))
            nb_ks.append(ks2(pseudo, sb))
            nb_dev.append(devb)
        nb_ad, nb_ks, nb_dev = map(np.array, (nb_ad, nb_ks, nb_dev))
        p_ad = (np.sum(nb_ad >= ad) + 1) / (a.boot + 1)
        p_ks = (np.sum(nb_ks >= ks) + 1) / (a.boot + 1)
        p_dev = (np.sum(nb_dev >= dev) + 1) / (a.boot + 1)
        ms = metrics(ss)
        rows.append({"sample": lab, "n": len(ss), "t0_ns": t0, "deviance": dev,
                     "ndf": len(EDGES) - 2, "p_dev_boot": p_dev, "AD": ad, "p_AD_boot": p_ad,
                     "KS": ks, "p_KS_boot": p_ks, **ms})

        # Plots: linear overlay, log overlay, Q-Q
        fig, axs = plt.subplots(1, 3, figsize=(16, 4.4))
        for ax, logy in ((axs[0], False), (axs[1], True)):
            ax.hist(data, bins=EDGES, histtype="step", color=INK, lw=1.6, label=f"Sr-90 data (N={nd})")
            ax.hist(ss, bins=EDGES, histtype="step", color=S[0], lw=1.6,
                    weights=np.full(len(ss), nd / len(ss)), label=f"simulation, {lab}")
            style(ax)
            ax.set_xlabel("Δt (simulation shifted by fitted t0) [ns]", color=INK)
            ax.set_ylabel("events / 2 ns", color=INK)
            if logy:
                ax.set_yscale("log")
                ax.set_ylim(0.5, None)
        axs[0].legend(frameon=False, fontsize=8)
        axs[0].set_title(f"t0 = {t0:.1f} ns, deviance {dev:.0f} / {len(EDGES) - 2} bins", color=INK,
                         fontsize=10)
        axs[1].set_title("log scale", color=INK, fontsize=10)
        qq = np.linspace(0.5, 99.5, 199)
        axs[2].plot(np.percentile(ss, qq), np.percentile(data, qq), color=S[0], lw=2)
        lim = [min(data.min(), ss.min()), np.percentile(data, 99.5)]
        axs[2].plot(lim, lim, color=INK2, lw=1, ls="--")
        style(axs[2])
        axs[2].set_xlabel("simulation quantile [ns]", color=INK)
        axs[2].set_ylabel("data quantile [ns]", color=INK)
        axs[2].set_title("Q-Q (dashed: identical shapes)", color=INK, fontsize=10)
        fig.suptitle(f"Sr-90 data vs simulation: {lab}", color=INK)
        fig.tight_layout()
        fig.savefig(out / f"compare_{est}.png", dpi=150)
        plt.close(fig)

    df = pd.DataFrame(rows)
    df.to_csv(out / "compare_summary.csv", index=False, float_format="%.4g")
    cols = ["sample", "t0_ns", "median", "sigma68", "w10_90", "rise_q05_q50", "tail_gt_med+20",
            "tail_gt_med+50", "tail_gt_med+100", "early_lt_med-15", "deviance", "p_dev_boot",
            "AD", "p_AD_boot", "KS", "p_KS_boot"]
    pd.set_option("display.width", 250)
    print(df[[c for c in cols if c in df]].to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    print("Wrote", out)


if __name__ == "__main__":
    main()
