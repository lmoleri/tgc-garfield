#!/usr/bin/env python3
"""Sr-90/Y-90 beta source through scintillator 1, the TGC wall and on to scintillator 2.

A simple condensed-history MC (numpy only, no Geant4). It writes the betas that fire both
scintillators, as they enter the TGC gas gap: position, direction and kinetic energy. These
become the tracks for `tgc_timing --tracks`.

  beta_source_mc.py --out results/beta/tracks.csv [--n-decays 2e6] [--geometry geom.json]

Physics:
- Spectra. Sr-90 (Q = 0.546 MeV, allowed) and Y-90 (Q = 2.280 MeV, unique first-forbidden,
  shape factor p^2 + q^2), in secular equilibrium (one beta of each per chain). Both use
  the non-relativistic Fermi function.
- Transport in 0.05 mm steps:
  - collision energy loss from the Rohrlich-Carlson formula, with no straggling;
  - multiple scattering as Gaussian angles from the Highland formula, with the log term
    evaluated over the path so far;
  - no backscatter, no single large-angle scattering, no bremsstrahlung.
- Trigger. The beta must cross scintillator 1 and reach scintillator 2 (both 5 x 10 mm), with
  more than --e-min-keV of kinetic energy left at scintillator 2. The scintillator
  thresholds in volts are not converted to energy.

Geometry: layers along +y, as a JSON list of {name, material, thickness_mm, gap_before_mm}.
The default is an assumed stack (see DEFAULT_GEOM) until the real one is known.
Coordinates: x is across the wires, z is along the wires, and the beam travels along +y.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ME = 0.51099895  # MeV
ALPHA = 1 / 137.035999
# material: density g/cm3, Z/A, mean excitation I [eV], radiation length X0 [cm]
MAT = {
    "polystyrene": (1.06, 0.5377, 68.7, 42.4),   # plastic scintillator (PVT similar)
    "fr4": (1.85, 0.5290, 110.0, 17.5),
    "air": (0.0012, 0.4992, 85.7, 30390.0),
    "arco2": (0.00184, 0.4900, 188.0, 12030.0),
    "mylar": (1.40, 0.5203, 78.7, 28.5),
    "al": (2.699, 0.4818, 166.0, 8.897),
}
DEFAULT_GEOM = dict(
    source_to_first_mm=10.0, source_radius_mm=0.0,
    scint_x_mm=5.0, scint_z_mm=10.0,
    layers=[  # order along the beam; the gas layer is where tracks are recorded
        dict(name="sci1", material="polystyrene", thickness_mm=1.0, gap_before_mm=0.0),
        dict(name="wall1", material="fr4", thickness_mm=1.6, gap_before_mm=10.0),
        dict(name="gas", material="arco2", thickness_mm=2.8, gap_before_mm=0.0),
        dict(name="wall2", material="fr4", thickness_mm=1.6, gap_before_mm=0.0),
        dict(name="sci2", material="polystyrene", thickness_mm=1.0, gap_before_mm=10.0),
    ])


def fermi(Z, T):
    E = T + ME
    p = np.sqrt(E**2 - ME**2)
    eta = ALPHA * Z * E / p
    return 2 * np.pi * eta / (1 - np.exp(-2 * np.pi * eta))


def sample_spectrum(Q, Zd, forbidden, n, rng):
    T = np.linspace(1e-4, Q - 1e-6, 4000)
    E = T + ME
    p = np.sqrt(E**2 - ME**2)
    q = Q - T
    w = p * E * q**2 * fermi(Zd, T)
    if forbidden:
        w = w * (p**2 + q**2)
    c = np.cumsum(w)
    c /= c[-1]
    return np.interp(rng.random(n), c, T)


def dedx(T, mat):
    """Collision stopping power [MeV/cm], Rohrlich-Carlson, no density effect."""
    rho, ZA, I, _ = MAT[mat]
    tau = T / ME
    g = tau + 1
    b2 = 1 - 1 / g**2
    F = 1 - b2 + (tau**2 / 8 - (2 * tau + 1) * np.log(2)) / g**2
    L = np.log(tau**2 * (tau + 2) / (2 * (I * 1e-6 / ME) ** 2)) + F
    return 0.1535 * rho * ZA / b2 * np.maximum(L, 0.1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-decays", type=float, default=2e6)
    ap.add_argument("--geometry", default=None)
    ap.add_argument("--e-min-keV", type=float, default=20.0)
    ap.add_argument("--step-mm", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()
    geom = DEFAULT_GEOM if a.geometry is None else json.load(open(a.geometry))
    rng = np.random.default_rng(a.seed)
    n = int(a.n_decays)

    # one Sr and one Y beta per chain; isotropic emission, keep the forward hemisphere
    T = np.concatenate([sample_spectrum(0.546, 39, False, n, rng),
                        sample_spectrum(2.280, 40, True, n, rng)])
    iso = np.concatenate([np.zeros(n, int), np.ones(n, int)])
    m = len(T)
    cth = rng.random(m)  # forward hemisphere (cos theta uniform in 0..1)
    phi = rng.uniform(0, 2 * np.pi, m)
    sth = np.sqrt(1 - cth**2)
    d = np.stack([sth * np.cos(phi), cth, sth * np.sin(phi)], 1)
    r0 = geom.get("source_radius_mm", 0.0) * np.sqrt(rng.random(m))
    p0 = rng.uniform(0, 2 * np.pi, m)
    pos = np.stack([r0 * np.cos(p0), np.zeros(m), r0 * np.sin(p0)], 1)
    # quick geometric pre-selection: must hit scintillator 1
    y1 = geom["source_to_first_mm"]
    hx = pos[:, 0] + d[:, 0] / d[:, 1] * y1
    hz = pos[:, 2] + d[:, 2] / d[:, 1] * y1
    keep = (np.abs(hx) <= geom["scint_x_mm"] / 2) & (np.abs(hz) <= geom["scint_z_mm"] / 2)
    T, iso, d, pos = T[keep], iso[keep], d[keep], pos[keep]
    pos = pos + d / d[:, 1:2] * y1
    alive = np.ones(len(T), bool)
    lpath = np.zeros(len(T))  # material path in X0 units, for the Highland log term
    rec = None
    print(f"{n} decay chains, {len(T)} betas hit scintillator 1")

    def transport(mat, thick_mm, layer_y0):
        nonlocal T, d, pos, alive, lpath
        _, _, _, X0 = MAT[mat]
        ylim = layer_y0 + thick_mm
        for _ in range(int(20 * thick_mm / a.step_mm) + 10):
            act = alive & (pos[:, 1] < ylim - 1e-9)
            if not act.any():
                break
            i = np.nonzero(act)[0]
            # step limited so a straight step does not overshoot the layer
            s = np.minimum(a.step_mm, (ylim - pos[i, 1]) / np.maximum(d[i, 1], 1e-3))
            s = np.maximum(s, 1e-4)
            pos[i] += d[i] * s[:, None]
            T[i] -= dedx(T[i], mat) * s * 0.1
            dead = T[i] <= 0.005
            alive[i[dead]] = False
            j = i[~dead]
            if mat in ("air", "arco2"):
                continue  # negligible scattering
            sj = s[~dead] * 0.1 / X0
            lpath[j] += sj
            Tj = T[j]
            E = Tj + ME
            pc = np.sqrt(E**2 - ME**2)
            beta = pc / E
            th0 = 13.6 / (beta * pc) * np.sqrt(sj) * (1 + 0.038 * np.log(np.maximum(lpath[j], 1e-6)))
            th0 = np.clip(th0, 0, 1.0)
            # rotate direction by two small Gaussian angles
            ax, az = rng.normal(0, th0), rng.normal(0, th0)
            dd = d[j]
            u = np.cross(dd, np.array([0, 0, 1.0]))
            un = np.linalg.norm(u, axis=1, keepdims=True)
            u = np.where(un > 1e-6, u / np.maximum(un, 1e-12), np.array([1.0, 0, 0]))
            v = np.cross(dd, u)
            nd = dd + ax[:, None] * u + az[:, None] * v
            nd /= np.linalg.norm(nd, axis=1, keepdims=True)
            d[j] = nd
            back = d[:, 1] <= 0.02
            alive &= ~back  # backward-going electrons are lost (no backscatter tracking)
        alive &= pos[:, 1] >= ylim - 1e-6

    y = y1
    for L in geom["layers"]:
        gap = L.get("gap_before_mm", 0.0)
        if gap > 0:
            transport("air", gap, y)
            y += gap
        if L["name"] == "gas":
            rec = dict(x=pos[:, 0].copy(), z=pos[:, 2].copy(), dx=d[:, 0].copy(), dy=d[:, 1].copy(),
                       dz=d[:, 2].copy(), T=T.copy(), ok=alive.copy())
        if L["name"].startswith("sci") and L is not geom["layers"][0]:
            inside = (np.abs(pos[:, 0]) <= geom["scint_x_mm"] / 2) & (np.abs(pos[:, 2]) <= geom["scint_z_mm"] / 2)
            alive &= inside & (T * 1e3 > a.e_min_keV)
            break  # entering scintillator 2 is enough to fire it
        transport(L["material"], L["thickness_mm"], y)
        y += L["thickness_mm"]

    ok = alive & rec["ok"]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    import pandas as pd
    df = pd.DataFrame(dict(x_mm=rec["x"][ok], z_mm=rec["z"][ok], dx=rec["dx"][ok], dy=rec["dy"][ok],
                           dz=rec["dz"][ok], T_MeV=rec["T"][ok], isotope=np.where(iso[ok], "Y90", "Sr90")))
    df.to_csv(out, index=False, float_format="%.6g")
    th = np.degrees(np.arccos(df.dy))
    print(f"coincidences: {len(df)}  (Y-90 fraction {np.mean(df.isotope == 'Y90'):.3f})")
    print("kinetic energy at gas entry, 5/50/95 % [MeV]:", np.round(np.percentile(df.T_MeV, [5, 50, 95]), 3))
    print("angle to the normal, 50/90/99 % [deg]:", np.round(np.percentile(th, [50, 90, 99]), 1))
    print("projected angle across wires (x), 50/90 % [deg]:",
          np.round(np.percentile(np.abs(np.degrees(np.arctan2(df.dx, df.dy))), [50, 90]), 1))
    json.dump(geom, open(out.with_suffix(".geometry.json"), "w"), indent=2)
    print("Wrote", out)


if __name__ == "__main__":
    main()
