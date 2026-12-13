#!/usr/bin/env python3
"""Offline readout + timing for tgc_timing events (Sr-90 comparison, stages 1 and 3).

Rebuilds each event's integrated charge signal from the stored per-electron arrival
times and gains and the single-avalanche template, optionally shapes it like a
charge-sensitive preamplifier, then times it like the Sr-90 analysis:
t_TGC = first crossing of `frac` (default 10 %) of the signal maximum, the maximum
taken over the scope window.

  offline_timing.py results/<run>/timing.root --out results/<run>/offline.npz \
      [--rise-ns 0,50] [--frac 0.1] [--window-ns 700] [--dt-ns 0.5]

Stage 1 is the noiseless case. Noise, scope sampling and quantization, the 0.02
amplitude cut and single-wire readout come in stage 3.

Signal model, per event:  Q(t) = sum_i g_i * Qtmpl(t - t_i)
  Qtmpl = the cumulative induced charge per unit gain on all ten wires (template at
  angle 0; the templates differ by < 1 % with angle). The preamplifier is an ideal
  integrator, optionally followed by a one-pole low-pass of time constant rise_ns
  (10-90 % rise of a step = 2.2 * rise_ns). There is no decay: over 1 us a CSP with a
  decay of tens of us is close to ideal.

The output .npz holds, per event: distance_mm, t_first, t_cfd_raw (the existing
estimator), q_max (signal maximum, in units of electrons x gain), and t10_<rise> for
each rise time.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import uproot


def load_template(f):
    td = f["templates"]
    key = [k for k in td.keys(cycle=False) if k.startswith("Qcum_angle0")][0]
    x, y = np.asarray(td[key].values()[0]), np.asarray(td[key].values()[1])
    # hadd merges TGraphs by appending points: keep the first monotonic copy only.
    bad = np.nonzero(np.diff(x) <= 0)[0]
    n = bad[0] + 1 if len(bad) else len(x)
    return x[:n], y[:n]


def lowpass(Q, dt, tau):
    """One-pole low-pass along the last axis (exact for piecewise-linear input)."""
    if tau <= 0:
        return Q
    a = 1.0 - np.exp(-dt / tau)
    out = np.empty_like(Q)
    v = np.zeros(Q.shape[:-1])
    for k in range(Q.shape[-1]):
        v += a * (Q[..., k] - v)
        out[..., k] = v
    return out


def first_crossing(t, S, frac):
    """Per row: first time S reaches frac * max(S) (linear interpolation)."""
    smax = S.max(axis=1)
    thr = frac * smax
    above = S >= thr[:, None]
    k = above.argmax(axis=1)
    rows = np.arange(len(S))
    k0 = np.maximum(k - 1, 0)
    s0, s1 = S[rows, k0], S[rows, k]
    with np.errstate(invalid="ignore", divide="ignore"):
        f = np.where(s1 > s0, (thr - s0) / (s1 - s0), 0.0)
    tc = t[k0] + np.clip(f, 0, 1) * (t[k] - t[k0])
    tc[k == 0] = t[0]
    tc[smax <= 0] = np.nan
    return tc, smax


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--out", required=True)
    ap.add_argument("--rise-ns", default="0,20,50")
    ap.add_argument("--frac", type=float, default=0.10)
    ap.add_argument("--window-ns", type=float, default=700.0,
                    help="signal window after the track crossing (scope: ~700 ns after t_ref)")
    ap.add_argument("--dt-ns", type=float, default=0.5)
    ap.add_argument("--chunk", type=int, default=500)
    a = ap.parse_args()

    f = uproot.open(a.root)
    tx, tq = load_template(f)
    if tx[-1] < a.window_ns:
        raise SystemExit(f"template only reaches {tx[-1]:.0f} ns < window {a.window_ns} ns")
    ev = f["events"].arrays(["distance_mm", "t_first", "t_cfd", "arrival_t", "arrival_gain"],
                            library="np")
    n = len(ev["distance_mm"])
    t = np.arange(0.0, a.window_ns + a.dt_ns / 2, a.dt_ns)
    rises = [float(r) for r in a.rise_ns.split(",")]
    res = {f"t10_rise{r:g}": np.full(n, np.nan) for r in rises}
    qmax = np.full(n, np.nan)

    for s in range(0, n, a.chunk):
        idx = range(s, min(n, s + a.chunk))
        Q = np.zeros((len(idx), len(t)))
        for j, i in enumerate(idx):
            ta, ga = ev["arrival_t"][i], ev["arrival_gain"][i]
            for ti, gi in zip(ta, ga):
                Q[j] += gi * np.interp(t - ti, tx, tq, left=0.0)
        qmax[s:s + len(idx)] = Q.max(axis=1)
        for r in rises:
            S = lowpass(Q, a.dt_ns, r)
            tc, _ = first_crossing(t, S, a.frac)
            res[f"t10_rise{r:g}"][s:s + len(idx)] = tc
        print(f"  {min(n, s + a.chunk)}/{n}", flush=True)

    np.savez(a.out, distance_mm=ev["distance_mm"], t_first=ev["t_first"],
             t_cfd_raw=np.array([x[0] for x in ev["t_cfd"]]), q_max=qmax,
             frac=a.frac, window_ns=a.window_ns, **res)
    print("Wrote", a.out)


if __name__ == "__main__":
    main()
