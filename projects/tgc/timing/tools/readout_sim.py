#!/usr/bin/env python3
"""Stage 3: put simulated TGC events through the measured readout and Luca's timing analysis.

  readout_sim.py --root results/sr90_2000V_stage1/timing.root \
      --wfm-prefix data/raw/<run>_ch --data-events results/sr90_reco/luca_method_events.csv \
      --out results/sr90_stage3 [--n-sim 10000] [--tau-ns 15] [--amp-mode scale|quantile]

Chain, all on the scope's own grid (0.16 ns, 6250 samples, 1 us):
  1. Signal: Q(t) = sum_i g_i Qtmpl(t - t_i), from the simulated per-electron arrivals and
     Polya gains, with the single-avalanche template (ions to 1.2 us). The event starts at
     a trigger time drawn from the data's t_ref distribution, plus --t-offset-ns.
  2. Preamplifier: ideal charge integration (the CR-110 decay is far longer than 1 us),
     then a one-pole low-pass of --tau-ns. The default of 15 ns fits the measured mean
     pulse shape best.
  3. Amplitude, two modes:
     - 'scale': one conversion factor (V per unit simulated charge), chosen so that the
       median pulse maximum matches the data.
     - 'quantile': each event is rescaled so that the amplitude distribution matches the
       data exactly. This takes the beta-vs-muon energy-loss question out of the
       comparison.
  4. Noise and baseline: real signal-free scope frames (sample-to-sample noise, as
     recorded), plus a linear baseline drift. The drift slope is drawn from the slopes
     measured in the data before the trigger, which come from pile-up tails.
  5. Analysis, identical to tgc_fixed_threshold.analyze_tgc_fixed_threshold with the
     notebook's 2000 V settings:
     - baseline = mean over 10-100 ns of the record, then divide by the gain factor 1.4;
     - Savitzky-Golay filter (101 samples, order 1);
     - first rising crossing of 20 mV that stays above for 3 samples, at the first
       sample, inside the gate t_ref + (-20, 200) ns and t <= 600 ns.
     t_ref gets Gaussian jitter equal to half the measured sigma(t_sci1 - t_sci2).
  The same analysis code is first run on the data frames and must reproduce the CSV.

Output: sim_events.csv (distance, amplitude, t_wire, delta_t, detected), data_check.txt.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import uproot
from scipy.signal import fftconvolve, lfilter, savgol_filter

sys.path.insert(0, str(Path(__file__).parent))
from tekwfm_reader import read_wfm  # noqa: E402

GAIN_FACTOR = 1.4
THR = 0.020
NCONS = 3
GATE = (-20.0, 200.0)
TMAX = 600.0
BASE = (10.0, 100.0)


def luca_baseline(y, tr):
    m = (tr >= BASE[0]) & (tr <= BASE[1])
    return (y - y[:, m].mean(1)[:, None]) / GAIN_FACTOR


def luca_time(yf, tr, tref):
    """Vectorised _first_rising_threshold + first_sample timing. Returns t_wire (nan if none)."""
    n, ns = yf.shape
    above = yf > THR
    run = above.copy()
    for k in range(1, NCONS):
        run[:, :-k] &= above[:, k:]
        run[:, -k:] = False
    prev = np.zeros_like(above)
    prev[:, 1:] = above[:, :-1]
    start = run & ~prev
    gate = (tr[None, :] >= (tref + GATE[0])[:, None]) & (tr[None, :] <= (tref + GATE[1])[:, None]) \
        & (tr[None, :] <= TMAX)
    # the crossing index must leave room for NCONS samples inside the gate (as in Luca's loop)
    last = np.where(gate.any(1), ns - 1 - np.argmax(gate[:, ::-1], 1), -1)
    idx = np.arange(ns)[None, :]
    cand = start & gate & (idx <= (last - NCONS + 1)[:, None])
    has = cand.any(1)
    k = np.argmax(cand, 1)
    return np.where(has, tr[k], np.nan)


def frac_times(yf, tr, fracs=(0.1, 0.5, 0.9)):
    """First crossing of each fraction of the record maximum (no interpolation)."""
    mx = yf.max(1)
    return [tr[np.argmax(yf >= f * mx[:, None], 1)] for f in fracs]


def early_frac(yf, tr, tref, lags=(10, 20, 40, 80, 150)):
    """Signal at t_ref + lag divided by the record maximum (charge collected early)."""
    mx = yf.max(1)
    out = {}
    for L in lags:
        k = np.clip(np.searchsorted(tr, tref + L), 0, len(tr) - 1)
        out[f"f{L}"] = yf[np.arange(len(yf)), k] / np.where(mx > 0, mx, np.nan)
    return out


def load_template(f):
    x, y = f["templates/Qcum_angle0"].values()
    x, y = np.asarray(x), np.asarray(y)
    bad = np.nonzero(np.diff(x) <= 0)[0]
    n = bad[0] + 1 if len(bad) else len(x)
    return x[:n], y[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--wfm-prefix", required=True)
    ap.add_argument("--data-events", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-sim", type=int, default=10000)
    ap.add_argument("--tau-ns", type=float, default=15.0)
    ap.add_argument("--t-offset-ns", type=float, default=0.5)
    ap.add_argument("--amp-mode", default="scale", choices=["scale", "quantile"])
    ap.add_argument("--no-drift", action="store_true")
    ap.add_argument("--clip-v", type=float, default=None,
                    help="saturation of the recorded wire signal [V]; the data clip at ~0.758 V")
    ap.add_argument("--wander-sigma-mv", type=float, default=0.0,
                    help="stationary low-frequency baseline wander (Ornstein-Uhlenbeck), sigma at reference gain")
    ap.add_argument("--wander-tau-ns", type=float, default=3000.0, help="its correlation time")
    ap.add_argument("--pileup-rate-mhz", type=float, default=0.0,
                    help="rate of uncorrelated wire pulses (pile-up/accidentals) added to each record")
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--chunk", type=int, default=500)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    # ---------------- data ----------------
    t, w, _ = read_wfm(a.wfm_prefix + "1.wfm")
    tr = (t - t[0]) * 1e9
    dt = tr[1] - tr[0]
    W = luca_baseline(w, tr)
    Wf = savgol_filter(W, 101, 1, axis=1)
    ev = pd.read_csv(a.data_events)
    ev = ev[ev.reference_accepted]
    tref_d = ev.t_ref_ns.to_numpy()
    tw_d = luca_time(Wf[ev.event.to_numpy()], tr, tref_d)
    dt_d = tw_d - tref_d
    good = np.isfinite(dt_d)
    ref = ev.delta_t_ns.to_numpy()
    agree = np.allclose(dt_d[good], ref[good], atol=1e-6) and np.array_equal(good, np.isfinite(ref))
    amp_d = Wf[ev.event.to_numpy()].max(1)
    t10d, t50d, t90d = frac_times(Wf[ev.event.to_numpy()], tr)
    pd.DataFrame(dict(amp=amp_d, delta_t=dt_d, t10=t10d - tref_d, t50=t50d - tref_d,
                      t90=t90d - tref_d, **early_frac(Wf[ev.event.to_numpy()], tr, tref_d))).to_csv(out / "data_events.csv", index=False, float_format="%.5g")
    sci_sigma = np.std(ev.scint_dt_ns[np.abs(ev.scint_dt_ns - ev.scint_dt_ns.median()) < 5])
    with open(out / "data_check.txt", "w") as fh:
        fh.write(f"reimplemented analysis reproduces data delta_t: {agree} (N={good.sum()})\n")
        fh.write(f"sigma(t_sci1-t_sci2) = {sci_sigma:.3f} ns\n")
    print(open(out / "data_check.txt").read())

    # noise donors: frames whose filtered wire never leaves +-20 mV
    quiet = np.nonzero((Wf.max(1) - Wf.min(1)) < 0.02)[0]
    donors = W[quiet] - np.array([np.polyval(np.polyfit(tr, W[j], 1), tr) for j in quiet])
    # baseline-drift slopes before the trigger (pile-up tails), V/ns
    slopes = []
    for e, tref in zip(ev.event, tref_d):
        m = (tr >= 10) & (tr <= tref - 25)
        slopes.append(np.polyfit(tr[m], Wf[e, m], 1)[0])
    slopes = np.array(slopes)
    print(f"{len(quiet)} noise donor frames; drift slope 5/50/95 % = "
          f"{np.percentile(slopes, [5, 50, 95]) * 1e3} mV/ns")

    # ---------------- simulation ----------------
    f = uproot.open(a.root)
    tx, tq = load_template(f)
    kern = np.interp(np.arange(len(tr)) * dt, tx, tq)  # Q per unit gain on the scope grid
    sev = f["events"].arrays(["distance_mm", "arrival_t", "arrival_gain"], library="np")
    dist = sev["distance_mm"]
    w_uni = np.where((dist == dist.min()) | (dist == dist.max()), 0.5, 1.0)
    pick = rng.choice(len(dist), a.n_sim, replace=False, p=w_uni / w_uni.sum())
    tref_s = rng.choice(tref_d, a.n_sim)
    b_lp, a_lp = ([1 - np.exp(-dt / a.tau_ns)], [1, -np.exp(-dt / a.tau_ns)]) if a.tau_ns > 0 else ([1], [1])

    qmax = np.empty(a.n_sim)
    shapes = []  # keep noiseless shaped signals in chunks
    for s in range(0, a.n_sim, a.chunk):
        ids = pick[s:s + a.chunk]
        H = np.zeros((len(ids), len(tr)))
        for j, i in enumerate(ids):
            tt = (tref_s[s + j] + a.t_offset_ns + sev["arrival_t"][i]) / dt
            k0 = np.floor(tt).astype(int)
            fr = tt - k0
            ok = (k0 >= 0) & (k0 < len(tr) - 1)
            np.add.at(H[j], k0[ok], sev["arrival_gain"][i][ok] * (1 - fr[ok]))
            np.add.at(H[j], k0[ok] + 1, sev["arrival_gain"][i][ok] * fr[ok])
        Q = fftconvolve(H, kern[None, :], axes=1)[:, :len(tr)]
        Q = lfilter(b_lp, a_lp, Q, axis=1)
        shapes.append(Q.astype(np.float32))
        qmax[s:s + len(ids)] = Q.max(1)
    # amplitude calibration (the savgol filter barely changes a ~100 ns rise; use raw max)
    if a.amp_mode == "scale":
        kV = np.median(amp_d) / np.median(qmax)
        scale = np.full(a.n_sim, kV)
    else:
        order = np.argsort(np.argsort(qmax))
        target = np.quantile(amp_d, (order + 0.5) / a.n_sim)
        scale = np.where(qmax > 0, target / np.where(qmax > 0, qmax, 1.0), 0.0)
        kV = np.median(scale)

    # mean shaped pulse (normalized to 1 at its maximum) for the pile-up pulses
    tpu = np.arange(len(tr)) * dt
    pu_shape = lfilter(b_lp, a_lp, kern)
    pu_shape = pu_shape / pu_shape.max()
    fakes = []
    rows = []
    for c, s in enumerate(range(0, a.n_sim, a.chunk)):
        Q = shapes[c].astype(np.float64)
        n = len(Q)
        sl = slice(s, s + n)
        y = Q * scale[sl, None]
        y = y + donors[rng.integers(len(donors), size=n)]
        if not a.no_drift:
            y = y + rng.choice(slopes, n)[:, None] * (tr[None, :] - 55.0)
        if a.wander_sigma_mv > 0:
            ar = np.exp(-dt / a.wander_tau_ns)
            sg = a.wander_sigma_mv * 1e-3
            x = rng.normal(0, sg, n)
            wn = np.empty((n, len(tr)))
            kick = rng.normal(0, sg * np.sqrt(1 - ar**2), (n, len(tr)))
            for k in range(len(tr)):
                x = ar * x + kick[:, k]
                wn[:, k] = x
            y = y + wn
        if a.pileup_rate_mhz > 0:
            # uncorrelated pulses over the record and 1 us before it, shape = mean shaped signal,
            # amplitude drawn from the data pulse-height distribution
            span = 2000.0
            npu = rng.poisson(a.pileup_rate_mhz * 1e-3 * span, n)
            for j in np.nonzero(npu)[0]:
                for _ in range(npu[j]):
                    t0 = rng.uniform(-1000.0, 1000.0)
                    y[j] += rng.choice(amp_d) * np.interp(tr - t0, tpu, pu_shape, left=0.0)
        y = y * GAIN_FACTOR  # back to "recorded" volts, then Luca's chain
        if a.clip_v is not None:
            y = np.minimum(y, a.clip_v)  # scope / preamp saturation
        yb = luca_baseline(y, tr)
        yf = savgol_filter(yb, 101, 1, axis=1)
        tref_meas = tref_s[sl] + rng.normal(0, sci_sigma / 2, n)
        tw = luca_time(yf, tr, tref_meas)
        # fake-window diagnostic exactly as Luca: >=3 consecutive samples > thr in
        # [t_ref - 100, t_ref - 20] (t_ref ~ min(sci) here)
        fw = (tr[None, :] >= (tref_meas - 100)[:, None]) & (tr[None, :] <= (tref_meas - 20)[:, None])
        ab = (yf > THR) & fw
        r3 = ab[:, :-2] & ab[:, 1:-1] & ab[:, 2:]
        fakes.append(r3.any(1))
        t10, t50, t90 = frac_times(yf, tr)
        rows.append(pd.DataFrame(dict(distance_mm=dist[pick[sl]], q_max=qmax[sl], amp=yf.max(1),
                                      t10=t10 - tref_meas, t50=t50 - tref_meas, t90=t90 - tref_meas,
                                      **early_frac(yf, tr, tref_meas),
                                      t_wire=tw, delta_t=tw - tref_meas, detected=np.isfinite(tw))))
    df = pd.concat(rows, ignore_index=True)
    df.to_csv(out / "sim_events.csv", index=False, float_format="%.5g")
    x = df.delta_t[df.detected].to_numpy()
    q = np.percentile(x, [5, 15.865, 50, 84.135, 95])
    qd = np.percentile(dt_d[good], [5, 15.865, 50, 84.135, 95])
    fake = np.concatenate(fakes).mean() * 100
    msg = (f"amp mode {a.amp_mode}, tau {a.tau_ns} ns, kV {kV:.3g} V/unit, drift {not a.no_drift}, "
           f"pile-up {a.pileup_rate_mhz} MHz, wander {a.wander_sigma_mv} mV / {a.wander_tau_ns} ns\n"
           f"fake-window rate sim {fake:.2f} %  (data, Luca's script: 2.10 %)\n"
           f"efficiency sim {df.detected.mean() * 100:.1f} %  data {good.mean() * 100:.1f} %\n"
           f"sim  q5,16,50,84,95 = {np.round(q, 2)}  sigma68 {(q[3] - q[1]) / 2:.2f}\n"
           f"data q5,16,50,84,95 = {np.round(qd, 2)}  sigma68 {(qd[3] - qd[1]) / 2:.2f}\n")
    open(out / "summary.txt", "w").write(msg)
    np.savez(out / "sim_for_compare.npz", distance_mm=np.zeros(len(df)),  # already uniform
             delta_t_luca=df.delta_t.to_numpy())
    print(msg)


if __name__ == "__main__":
    main()
