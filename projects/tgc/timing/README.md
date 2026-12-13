# TGC timing study: time resolution vs track distance from the wire

A standalone subproject. It has its own CMake build and does not touch `../src/tgc_sim.cc`,
`../CMakeLists.txt` or `../config/`.

## Build and run
```bash
cd projects/tgc/timing
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DVDT_INCLUDE_DIR=/Users/luca/miniforge3/include \
  -DVDT_LIBRARY=/Users/luca/miniforge3/lib/libvdt.dylib \
  -DCMAKE_PREFIX_PATH="/Users/luca/Documents/software/Garfield++/local/garfield;/Users/luca/miniforge3"
cmake --build build -j4
export GARFIELD_INSTALL=/Users/luca/Documents/software/Garfield++/local/garfield
export HEED_DATABASE=$GARFIELD_INSTALL/share/Heed/database
./build/tgc_timing --config config/timing_default.json --out results/scan_100ev
./build/tgc_timing --out results/scan_2000ev --n-events 2000 --seed 777     # more stats
/Users/luca/miniforge3/bin/python3 tools/analyze_timing.py results/scan_100ev/timing.root [--data ref.csv]
```
CLI overrides: `--n-events N`, `--distances 0,0.1,...` (mm), `--seed S`. Run time is about
0.03 s/event near the wire and about 0.1 s/event at half pitch (single thread). For large
runs, start one process per distance with different seeds.

## Model (per event)
1. **Track**: TrackHeed, a 4 GeV mu- crossing the gap perpendicular to the cathodes (along y) at
   x = x_wire + d. Delta electrons are transported, so clusters are spread over the full 2.8 mm gap.
2. **Drift**: every conduction electron is drifted on its own with AvalancheMC (2 µm steps,
   gas-table diffusion ON, no multiplication), down to a wire. This gives its own arrival time,
   wire and arrival angle.
3. **Gain**: each arriving electron gets an **independent** Polya gain,
   Gamma(theta+1, G/(theta+1)), with theta = 0.5. G = 1e5 only sets the scale: with no noise, the
   CFD time does not depend on G.
4. **Signal**: the induced current on all 10 wires together (a TGC wire group). Each avalanche is
   a pre-computed template, tabulated for 16 arrival angles:
   - the avalanche electrons, an instantaneous charge 1 - phi_w(r0) = 3.7 % (Ramo);
   - the ion drifting out from r0 = a + 5 µm (DriftLineRKF in the analytic field, CO2+ mobility).

   The event current is I(t) = sum_i g_i dQ(t - t_i)/dt, integrated over each bin with no
   approximation (50 ps bins).
5. **Timing**: a digital CFD at fraction f = 0.2 of the peak, applied to:
   - the raw current;
   - the current after ideal one-pole low-pass filters with tau = 0.5, 2 and 5 ns.

   The first-electron arrival time is stored as the ideal limit.

## Outputs
- `results/<run>/timing.root`:
  - `events` tree: per event `t_cfd[]` (one entry per filter), `peak[]`, `t_first`, and
    per-electron `arrival_t`, `arrival_gain`, `arrival_wire`, `arrival_x0/y0` (start position);
    `r_closest_cluster_mm` / `y_closest_cluster_mm` (closest Heed cluster to any wire) and
    `r_first_electron_mm` (start distance of the first-arriving electron);
  - `meta` tree: the filter taus and the CFD fraction;
  - `templates/`: the avalanche templates;
  - `waveforms/`: example waveforms;
  - `config_json`: the config used.
- `summary.csv`: mean, RMS and sigma68 (half-width of the central 68 %) per distance and
  estimator, with bootstrap errors.
- Plots:
  - `resolution_vs_distance.png`
  - `mean_time_vs_distance.png`
  - `time_distributions.png`
  - `waveforms_and_template.png`
- `tools/plot_cluster_tail.py <root>`: plots of where the late tail comes from (closest-cluster
  position and the gain of the first avalanche).
- `tools/plot_report_extras.py`: extra figures for `../docs/timing_report.tex` (one event per filter;
  statistics and bin-size checks). The report is compiled from `docs/` with pdflatex and reads its
  figures from `results/`.
- `--data ref.csv` (`distance_mm,sigma_ns[,sigma_err_ns][,label]`) overlays measured points on
  the sigma68 panel.

## Assumptions and limits
- Gas: the cached Ar:CO2 70:30 table `../ar70_co2_30_..._n10_c2_pen.gas` at 1900 V. Penning
  r = 0.57 is enabled, but this only matters for gain, which does not enter here.
- **Attachment is OFF in the drift.** With attachment ON, AvalancheMC attached essentially every
  electron at its first step with this coarse (10-point, 2e7-collision) table. Its Townsend
  coefficient is also unusable for gain: DriftLineRKF integrates it to about 1e38. That is why
  the gain is a model and not taken from the table. Real attachment in Ar:CO2 at these fields is
  small.
- The raw-current CFD is not well defined at infinite bandwidth. The avalanche-electron spike
  (about 50 ps) dominates the peak, so the result depends on the bin size: going from 50 ps to
  10 ps bins lowers sigma68 by up to about 10 %. The low-pass variants do not depend on the bin
  size.
- There is no electronics response, no noise, no space charge, and no ion-cloud or angular
  spread of the avalanche. All of the avalanche charge starts at one point, r0 = a + 5 µm.
  Avalanche time development (tens of ps) is neglected.
- The ion mobility is CO2+ in pure CO2, used as a stand-in for Ar:CO2.
- There is a single track angle (normal incidence) and no magnetic field.

## Sr-90 comparison
Full write-up: `../docs/timing_report_v2.tex`, Section 7. The commands are in its appendix.
The raw Tektronix files (`data/raw/`, 181 MB) and the measured Δt CSV (`data/sr90_delta_t_2000V.csv`) are kept locally, not in git.

Configs:
- `config/timing_sr90_2000V.json`: the timing config at 2000 V (d = 0–0.9 mm in 0.05 mm steps, 1.2 µs template).
- `config/beta_geometry_sr90.json`: the scintillator / FR4 / gas stack for the beta source model.

Programs and scripts:
- `tgc_timing --tracks file.csv`: optional. Each row is a beta track (`x_mm, z_mm, dx, dy, dz, T_MeV, ...`) that starts at the cathode. Without the option, the output is unchanged.
- `src/electron_arrival.cc`: single electrons released in the wire plane, uniform in distance from the wire. Their arrival times are plotted by `tools/plot_arrival.py`.
- `tools/beta_source_mc.py`: Sr-90/Y-90 betas from a point source on one scintillator. It applies energy loss and multiple scattering, requires a hit in both scintillators, and writes the tracks at gas entry.
- `tools/tekwfm_reader.py`: reads Tektronix WFM#003 files, including FastFrame.
- `tools/readout_sim.py`:
  - turns simulated arrivals into waveforms (charge template, one-pole CSP rise, amplitude scale, recorded noise, and optional baseline wander `--wander-sigma-mv/--wander-tau-ns`);
  - applies the data analysis exactly (fixed 20 mV threshold, 3 consecutive samples, Savitzky–Golay filter, scintillator CFD reference);
  - checks that this analysis reproduces the measured CSV event by event.
  It needs scipy, which miniforge does not have, so run it in a venv.
- `tools/compare_data.py`: fits the time offset, computes shape metrics, runs AD/KS/G-tests with bootstrap p-values, and draws overlay and Q–Q plots. It is numpy only.
- `tools/offline_timing.py`: an older offline timer (10 % of max, no noise), used for stage 1 of the report.
- `tools/plot_sr90_report.py`: makes the figures for Section 7 of the report.
