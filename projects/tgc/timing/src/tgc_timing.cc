// tgc_timing — TGC time resolution vs muon-track distance from the wire.
//
// Standalone program (does not touch ../src/tgc_sim.cc). Model, per event:
//   1. TrackHeed: a muon (default 4 GeV) crosses the gas gap perpendicular to the
//      cathode planes (along +y) at x = x_wire + d. Clusters and delta electrons
//      give the primary conduction electrons, spread across the whole gap.
//   2. AvalancheMC (no multiplication, gas-table diffusion ON): EVERY primary
//      electron is drifted individually to a wire -> its own arrival time t_i,
//      wire and arrival angle.
//   3. Gain: EACH arriving electron gets an INDEPENDENT Polya-distributed gain
//      g_i ~ Gamma(theta+1, G/(theta+1)). (tgc_sim instead scales one avalanche by
//      N; that loses the per-electron gain fluctuations that matter for timing.)
//   4. Signal: induced current on the sum of all wires ("anode" = a TGC wire
//      group). Each avalanche is represented by a pre-computed single-avalanche
//      template: the avalanche electrons (step at t=0, from Ramo, 1 - phi_w(r0))
//      plus the ion drifting away from r0 = a + avalanche_offset_um (DriftLineRKF
//      on the analytic field; Ramo charge phi_w(r0) - phi_w(x_ion(t))). Templates
//      are tabulated for N arrival angles around the wire. The event current is
//          I(t) = sum_i g_i * dQ_tmpl(t - t_i)/dt   (bin-integrated, exact).
//   5. Timing: digital constant-fraction (first crossing of f * peak, linear
//      interpolation) on the raw bin-integrated current and on copies passed
//      through ideal one-pole low-pass filters (signal.lowpass_tau_ns; 0 = raw).
//      The first-electron arrival time t_first is stored too (ideal limit).
//      No electronics response, no noise, no space charge.
//
// Usage (run from projects/tgc/timing so relative paths in the config resolve):
//   ./build/tgc_timing --config config/timing_default.json --out results/<name>
//        [--n-events N] [--distances 0,0.1,...] [--seed S]
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include <TDirectory.h>
#include <TFile.h>
#include <TGraph.h>
#include <TH1D.h>
#include <TNamed.h>
#include <TRandom.h>
#include <TTree.h>

#include "Garfield/AvalancheMC.hh"
#include "Garfield/ComponentAnalyticField.hh"
#include "Garfield/DriftLineRKF.hh"
#include "Garfield/MediumMagboltz.hh"
#include "Garfield/Random.hh"
#include "Garfield/RandomEngineRoot.hh"
#include "Garfield/Sensor.hh"
#include "Garfield/TrackHeed.hh"
#include "nlohmann/json.hpp"

namespace fs = std::filesystem;
using json = nlohmann::json;
using namespace Garfield;

// ─── Configuration ────────────────────────────────────────────────────────────
struct Cfg {
  // geometry
  double pitchCm = 0.18, wireDiamUm = 50., gapCm = 0.14, wireV = 1900.;
  int nWires = 10, refWire = 5;  // track distance measured from this wire
  // gas
  std::string gasFile = "../ar70_co2_30_T293_P760_Ee2000_Ef100v-400k_n10_c2_pen.gas";
  bool penning = true;
  std::string ionMobility = "IonMobility_CO2+_CO2.txt";
  double temperatureK = 293.15, pressureTorr = 760.;
  // track
  std::string particle = "mu-";
  double momentumGeV = 4.;
  bool deltaTransport = true;
  // scan
  std::vector<double> distancesMm{0., 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9};
  int nEvents = 100;
  unsigned long seed = 12345;
  // drift
  double driftStepUm = 2.;  // AvalancheMC fixed distance step
  bool diffusion = true;
  bool attachment = false;  // gas-table eta is unreliable (coarse n10/c2 table)
  double arrivalTolUm = 3.;  // endpoint within a + tol of a wire = arrived
  // gain
  double meanGain = 1.e5;   // only a scale for CFD timing (no noise)
  double polyaTheta = 0.5;  // Polya shape; theta = 0 -> exponential (Furry)
  // signal
  double avalancheOffsetUm = 5.;  // r0 - a: where avalanche electrons/ions are born
  int nTemplateAngles = 16;
  double ionMaxStepUm = 1.;
  double templateLengthNs = 200.;
  double templateDtNs = 0.002;
  double windowNs = 150.;  // event signal window [0, windowNs]
  double binNs = 0.05;
  std::vector<double> lowpassTauNs{0., 0.5, 2., 5.};
  // timing
  double cfdFraction = 0.2;
  int nWaveformsSaved = 3;  // per distance
};

template <typename T>
void Get(const json& j, const char* sec, const char* key, T& v) {
  if (j.contains(sec) && j[sec].contains(key)) v = j[sec][key].get<T>();
}

Cfg LoadCfg(const std::string& path) {
  Cfg c;
  std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot open config " + path);
  json j = json::parse(f, nullptr, true, true);
  Get(j, "geometry", "wire_pitch_cm", c.pitchCm);
  Get(j, "geometry", "wire_diameter_um", c.wireDiamUm);
  Get(j, "geometry", "gap_cm", c.gapCm);
  Get(j, "geometry", "n_wires", c.nWires);
  Get(j, "geometry", "wire_voltage_V", c.wireV);
  Get(j, "geometry", "reference_wire", c.refWire);
  Get(j, "gas", "gas_file", c.gasFile);
  Get(j, "gas", "enable_penning", c.penning);
  Get(j, "gas", "ion_mobility_file", c.ionMobility);
  Get(j, "gas", "temperature_K", c.temperatureK);
  Get(j, "gas", "pressure_Torr", c.pressureTorr);
  Get(j, "track", "particle", c.particle);
  Get(j, "track", "momentum_GeV", c.momentumGeV);
  Get(j, "track", "delta_electron_transport", c.deltaTransport);
  Get(j, "scan", "distances_mm", c.distancesMm);
  Get(j, "scan", "n_events", c.nEvents);
  Get(j, "scan", "random_seed", c.seed);
  Get(j, "drift", "step_um", c.driftStepUm);
  Get(j, "drift", "diffusion", c.diffusion);
  Get(j, "drift", "attachment", c.attachment);
  Get(j, "drift", "arrival_tolerance_um", c.arrivalTolUm);
  Get(j, "gain", "mean_gain", c.meanGain);
  Get(j, "gain", "polya_theta", c.polyaTheta);
  Get(j, "signal", "avalanche_offset_um", c.avalancheOffsetUm);
  Get(j, "signal", "n_template_angles", c.nTemplateAngles);
  Get(j, "signal", "ion_max_step_um", c.ionMaxStepUm);
  Get(j, "signal", "template_length_ns", c.templateLengthNs);
  Get(j, "signal", "template_dt_ns", c.templateDtNs);
  Get(j, "signal", "window_ns", c.windowNs);
  Get(j, "signal", "bin_ns", c.binNs);
  Get(j, "signal", "lowpass_tau_ns", c.lowpassTauNs);
  Get(j, "timing", "cfd_fraction", c.cfdFraction);
  Get(j, "output", "n_waveforms_saved", c.nWaveformsSaved);
  return c;
}

double WireX(const Cfg& c, int i) { return (i - (c.nWires - 1) / 2.) * c.pitchCm; }

// ─── Single-avalanche template: cumulative induced charge Q(tau) per unit gain ─
struct Template {
  double dt = 0.;
  double qe = 0.;          // avalanche-electron charge (instantaneous at tau = 0)
  std::vector<double> q;   // cumulative ion charge on grid tau_k = k*dt
  // Cumulative total charge at tau (0 for tau < 0; ions frozen past the end).
  double Q(double tau) const {
    if (tau < 0.) return 0.;
    const double u = tau / dt;
    const std::size_t k = static_cast<std::size_t>(u);
    if (k + 1 >= q.size()) return qe + q.back();
    const double f = u - k;
    return qe + q[k] * (1. - f) + q[k + 1] * f;
  }
};

Template MakeTemplate(const Cfg& c, ComponentAnalyticField& cmp, Sensor& sensor,
                      double angle) {
  const double a = 0.5e-4 * c.wireDiamUm;
  const double r0 = a + c.avalancheOffsetUm * 1.e-4;
  const double xw = WireX(c, c.refWire);
  const double x0 = xw + r0 * std::cos(angle), y0 = r0 * std::sin(angle);
  const double phi0 = cmp.WeightingPotential(x0, y0, 0., "anode");

  Template t;
  t.dt = c.templateDtNs;
  t.qe = 1. - phi0;  // electrons from r0 to the wire surface (phi_w = 1 there)

  DriftLineRKF rkf(&sensor);
  rkf.SetMaximumStepSize(c.ionMaxStepUm * 1.e-4);
  rkf.EnableSignalCalculation(false);
  rkf.DriftIon(x0, y0, 0., 0.);
  const std::size_t np = rkf.GetNumberOfDriftLinePoints();
  std::vector<double> tp(np), qp(np);
  for (std::size_t i = 0; i < np; ++i) {
    double x, y, z, tt;
    rkf.GetDriftLinePoint(i, x, y, z, tt);
    tp[i] = tt;
    qp[i] = phi0 - cmp.WeightingPotential(x, y, z, "anode");
  }
  const std::size_t nT = static_cast<std::size_t>(c.templateLengthNs / t.dt) + 1;
  t.q.resize(nT);
  std::size_t j = 0;
  for (std::size_t k = 0; k < nT; ++k) {
    const double tau = k * t.dt;
    while (j + 1 < np && tp[j + 1] < tau) ++j;
    if (j + 1 >= np) { t.q[k] = qp.back(); continue; }
    const double f = (tau - tp[j]) / std::max(tp[j + 1] - tp[j], 1e-12);
    t.q[k] = qp[j] + std::clamp(f, 0., 1.) * (qp[j + 1] - qp[j]);
  }
  return t;
}

// ─── Timing ───────────────────────────────────────────────────────────────────
// Digital CFD: first time the signal reaches f * max (linear interpolation).
// Extension point: add leading-edge threshold / analog delay-line CFD here.
double TimeCFD(const std::vector<double>& s, double dt, double frac, double& peak) {
  const auto it = std::max_element(s.begin(), s.end());
  peak = *it;
  if (peak <= 0.) return NAN;
  const double thr = frac * peak;
  for (std::size_t k = 0; k < s.size(); ++k) {
    if (s[k] >= thr) {
      if (k == 0) return 0.5 * dt;
      const double f = (thr - s[k - 1]) / (s[k] - s[k - 1]);
      return (k - 1 + 0.5 + f) * dt;  // bin centres
    }
  }
  return NAN;
}

std::vector<double> LowPass(const std::vector<double>& x, double dt, double tau) {
  if (tau <= 0.) return x;
  std::vector<double> y(x.size());
  const double al = 1. - std::exp(-dt / tau);
  double v = 0.;
  for (std::size_t k = 0; k < x.size(); ++k) { v += al * (x[k] - v); y[k] = v; }
  return y;
}

// ─── CLI ──────────────────────────────────────────────────────────────────────
std::vector<double> ParseList(const std::string& s) {
  std::vector<double> v;
  std::stringstream ss(s);
  std::string tok;
  while (std::getline(ss, tok, ',')) if (!tok.empty()) v.push_back(std::stod(tok));
  return v;
}

int main(int argc, char** argv) {
  std::string cfgPath = "config/timing_default.json", outDir;
  long nEvOverride = -1, seedOverride = -1;
  std::string distOverride, tracksFile;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) throw std::runtime_error("missing value for " + a);
      return argv[++i];
    };
    if (a == "--config") cfgPath = next();
    else if (a == "--out") outDir = next();
    else if (a == "--n-events") nEvOverride = std::stol(next());
    else if (a == "--distances") distOverride = next();
    else if (a == "--seed") seedOverride = std::stol(next());
    else if (a == "--tracks") tracksFile = next();
    else { std::cerr << "unknown arg " << a << "\n"; return 1; }
  }
  Cfg c = LoadCfg(cfgPath);
  if (nEvOverride > 0) c.nEvents = nEvOverride;
  if (seedOverride >= 0) c.seed = seedOverride;
  if (!distOverride.empty()) c.distancesMm = ParseList(distOverride);
  if (outDir.empty()) outDir = "results/timing";
  // Optional external tracks (e.g. Sr-90 betas from tools/beta_source_mc.py): CSV with
  // header x_mm,z_mm,dx,dy,dz,T_MeV[,isotope]. Each row is one event; the track enters the
  // gap at y = -gap with x offset (x_mm folded into one wire cell around the reference wire)
  // and the given direction (dy > 0) and kinetic energy, as an electron. Without --tracks the
  // program is unchanged.
  struct ExtTrack { double x, dx, dy, dz, tMeV; };
  std::vector<ExtTrack> ext;
  if (!tracksFile.empty()) {
    std::ifstream tf(tracksFile);
    if (!tf) throw std::runtime_error("cannot open " + tracksFile);
    std::string line;
    std::getline(tf, line);  // header
    while (std::getline(tf, line)) {
      std::stringstream ls(line);
      std::string f;
      std::vector<double> v;
      for (int k = 0; k < 6 && std::getline(ls, f, ','); ++k) v.push_back(std::stod(f));
      if (v.size() < 6) continue;
      ext.push_back({v[0], v[2], v[3], v[4], v[5]});
    }
    if (nEvOverride > 0 && static_cast<std::size_t>(nEvOverride) < ext.size()) ext.resize(nEvOverride);
    c.nEvents = static_cast<int>(ext.size());
    c.distancesMm = {0.};
    std::cout << "External tracks: " << ext.size() << " from " << tracksFile << "\n";
  }
  fs::create_directories(outDir);

  // RNG: Garfield's own engine (drift, Heed) + std engine for gains.
  RandomEngineRoot eng;
  eng.SetSeed(c.seed);
  Random::SetEngine(eng);
  gRandom->SetSeed(c.seed);
  std::mt19937_64 rng(c.seed + 7919);
  std::gamma_distribution<double> polya(c.polyaTheta + 1., c.meanGain / (c.polyaTheta + 1.));

  // Gas.
  MediumMagboltz gas;
  if (!fs::exists(c.gasFile)) throw std::runtime_error("gas file not found: " + c.gasFile);
  gas.LoadGasFile(c.gasFile);
  gas.SetTemperature(c.temperatureK);
  gas.SetPressure(c.pressureTorr);
  if (c.penning && !gas.EnablePenningTransfer())
    std::cerr << "Warning: Penning transfer not available for this mixture\n";
  const char* gi = std::getenv("GARFIELD_INSTALL");
  if (!gi) throw std::runtime_error("GARFIELD_INSTALL not set (needed for ion mobility)");
  const std::string mob = std::string(gi) + "/share/Garfield/Data/" + c.ionMobility;
  if (!gas.LoadIonMobility(mob)) throw std::runtime_error("cannot load " + mob);

  // Geometry.
  ComponentAnalyticField cmp;
  cmp.SetMedium(&gas);
  cmp.AddPlaneY(-c.gapCm, 0., "cathode");
  cmp.AddPlaneY(+c.gapCm, 0., "cathode_top");
  for (int i = 0; i < c.nWires; ++i)
    cmp.AddWire(WireX(c, i), 0., c.wireDiamUm * 1e-4, c.wireV, "anode");
  cmp.AddReadout("anode");
  Sensor sensor;
  sensor.AddComponent(&cmp);
  const double xHalf = ((c.nWires - 1) / 2. + 1.) * c.pitchCm;
  // inclined external tracks need room along the wires
  const double zHalf = ext.empty() ? 0.5 : 3.0;
  sensor.SetArea(-xHalf, -c.gapCm, -zHalf, xHalf, c.gapCm, zHalf);

  const double a = 0.5e-4 * c.wireDiamUm;
  const double xRef = WireX(c, c.refWire);
  {
    double ex, ey, ez; Medium* m; int st;
    cmp.ElectricField(xRef + a, 0., 0., ex, ey, ez, m, st);
    std::cout << "Wire surface field: " << std::hypot(ex, ey) / 1e3 << " kV/cm\n";
  }

  // Templates.
  std::cout << "Building " << c.nTemplateAngles << " single-avalanche templates...\n";
  std::vector<Template> tmpl;
  for (int k = 0; k < c.nTemplateAngles; ++k)
    tmpl.push_back(MakeTemplate(c, cmp, sensor, 2. * M_PI * k / c.nTemplateAngles));
  std::cout << "  electron fraction qe = " << tmpl[0].qe << ", ion charge at "
            << c.templateLengthNs << " ns = " << tmpl[0].q.back() << "\n";

  // Transport.
  AvalancheMC drift(&sensor);
  drift.SetDistanceSteps(c.driftStepUm * 1e-4);
  drift.EnableDiffusion(c.diffusion);
  drift.EnableAttachment(c.attachment);
  drift.EnableSignalCalculation(false);
  TrackHeed track(&sensor);
  track.SetParticle(c.particle);
  track.SetMomentum(c.momentumGeV * 1e9);
  if (c.deltaTransport) track.EnableDeltaElectronTransport();

  // Output.
  const fs::path rootPath = fs::path(outDir) / "timing.root";
  TFile fout(rootPath.c_str(), "RECREATE");
  {
    std::ifstream f(cfgPath);
    std::stringstream ss; ss << f.rdbuf();
    TNamed("config_json", ss.str().c_str()).Write();
  }
  TDirectory* tdir = fout.mkdir("templates");
  tdir->cd();
  for (int k = 0; k < c.nTemplateAngles; k += std::max(1, c.nTemplateAngles / 4)) {
    const Template& t = tmpl[k];
    TGraph g;
    for (std::size_t i = 0; i < t.q.size(); i += 10) g.AddPoint(i * t.dt, t.Q(i * t.dt));
    g.SetName(Form("Qcum_angle%d", k));
    g.SetTitle(Form("cumulative induced charge per unit gain, angle %.0f deg;t [ns];Q [e]",
                    360. * k / c.nTemplateAngles));
    g.Write();
  }
  fout.cd();
  TDirectory* wdir = fout.mkdir("waveforms");

  const std::size_t nShape = c.lowpassTauNs.size();
  double distMm; int ev, nClusters, nElectrons, nArrived;
  double tFirst, tMedian, eDep, rClosestCl, yClosestCl, rFirstE;
  std::vector<double> tCfd(nShape), peak(nShape), arrT, arrG, arrX0, arrY0;
  std::vector<int> arrWire;
  TTree tree("events", "TGC timing events");
  tree.Branch("distance_mm", &distMm);
  tree.Branch("event", &ev);
  tree.Branch("n_clusters", &nClusters);
  tree.Branch("n_electrons", &nElectrons);
  tree.Branch("n_arrived", &nArrived);
  tree.Branch("e_dep_eV", &eDep);
  tree.Branch("t_first", &tFirst);
  tree.Branch("t_median_arrival", &tMedian);
  tree.Branch("t_cfd", &tCfd);
  tree.Branch("peak", &peak);
  tree.Branch("arrival_t", &arrT);
  tree.Branch("arrival_gain", &arrG);
  tree.Branch("arrival_wire", &arrWire);
  tree.Branch("arrival_x0", &arrX0);  // start position of each arriving electron [cm]
  tree.Branch("arrival_y0", &arrY0);
  // Closest Heed cluster (ionising collision, inside the gap) to any wire, and its y.
  tree.Branch("r_closest_cluster_mm", &rClosestCl);
  tree.Branch("y_closest_cluster_mm", &yClosestCl);
  // Start distance (to nearest wire) of the electron that arrived first.
  tree.Branch("r_first_electron_mm", &rFirstE);
  std::vector<double> lpTau = c.lowpassTauNs;
  double cfdFrac = c.cfdFraction;
  TTree meta("meta", "run settings");
  meta.Branch("lowpass_tau_ns", &lpTau);
  meta.Branch("cfd_fraction", &cfdFrac);
  meta.Fill();
  meta.Write();

  const std::size_t nBins = static_cast<std::size_t>(c.windowNs / c.binNs);
  std::vector<double> sig(nBins);
  const double tolR = a + c.arrivalTolUm * 1e-4;
  auto rWire = [&](double x, double y) {  // distance to the nearest wire centre [cm]
    double r = 1e9;
    for (int i = 0; i < c.nWires; ++i) r = std::min(r, std::hypot(x - WireX(c, i), y));
    return r;
  };
  const auto t0 = std::chrono::steady_clock::now();

  std::cout << "\n dist[mm]  events          <t_first>  rms     <t_cfd raw>  rms\n";
  for (double d : c.distancesMm) {
    distMm = d;
    const double xTrack = xRef + d * 0.1;
    std::vector<double> sumC, sumF;
    for (ev = 0; ev < c.nEvents; ++ev) {
      arrT.clear(); arrG.clear(); arrWire.clear(); arrX0.clear(); arrY0.clear();
      rClosestCl = yClosestCl = rFirstE = NAN;
      nClusters = nElectrons = 0; eDep = 0.;
      if (ext.empty()) {
        track.NewTrack(xTrack, -c.gapCm + 1e-6, 0., 0., 0., 1., 0.);
      } else {
        const ExtTrack& e = ext[ev];
        // fold the entry point into the cell of the reference wire: offset in [-p/2, p/2)
        const double p = c.pitchCm * 10.;
        const double off = std::fmod(std::fmod(e.x + 0.5 * p, p) + p, p) - 0.5 * p;
        distMm = off;
        track.SetParticle("e-");
        track.SetKineticEnergy(e.tMeV * 1e6);
        if (c.deltaTransport) track.EnableDeltaElectronTransport();
        track.NewTrack(xRef + off * 0.1, -c.gapCm + 1e-6, 0., 0., e.dx, e.dy, e.dz);
      }
      std::vector<std::pair<double, int>> arrivals;  // (time, template index)
      for (const auto& cl : track.GetClusters()) {
        ++nClusters;
        eDep += cl.energy;
        if (std::abs(cl.y) < c.gapCm) {
          const double r = 10. * rWire(cl.x, cl.y);
          if (!(r >= rClosestCl)) { rClosestCl = r; yClosestCl = 10. * cl.y; }
        }
        for (const auto& el : cl.electrons) {
          if (std::abs(el.y) >= c.gapCm) continue;
          ++nElectrons;
          if (!drift.DriftElectron(el.x, el.y, el.z, el.t)) continue;
          const auto& eps = drift.GetElectrons();
          if (eps.empty() || eps[0].path.empty()) continue;
          const auto& p = eps[0].path.back();
          if (std::getenv("TGC_TIMING_DEBUG")) std::cerr << "DBG start " << el.x << " " << el.y << " end " << p.x << " " << p.y << " t " << p.t << " st " << eps[0].status << " npts " << eps[0].path.size() << "\n";
          const int iw = static_cast<int>(std::lround(p.x / c.pitchCm + (c.nWires - 1) / 2.));
          if (iw < 0 || iw >= c.nWires) continue;
          const double dx = p.x - WireX(c, iw), dy = p.y;
          if (std::hypot(dx, dy) > tolR) continue;  // did not reach a wire
          double ang = std::atan2(dy, dx);
          if (ang < 0.) ang += 2. * M_PI;
          const int it = static_cast<int>(std::lround(ang / (2. * M_PI) * c.nTemplateAngles)) %
                         c.nTemplateAngles;
          const double g = polya(rng);
          arrivals.push_back({p.t, it});
          arrT.push_back(p.t); arrG.push_back(g); arrWire.push_back(iw);
          arrX0.push_back(el.x); arrY0.push_back(el.y);
        }
      }
      nArrived = static_cast<int>(arrT.size());
      std::fill(sig.begin(), sig.end(), 0.);
      for (std::size_t i = 0; i < arrivals.size(); ++i) {
        const Template& t = tmpl[arrivals[i].second];
        const double ti = arrivals[i].first;
        const std::size_t k0 = static_cast<std::size_t>(std::max(0., std::floor(ti / c.binNs)));
        double qPrev = t.Q(k0 * c.binNs - ti);
        for (std::size_t k = k0; k < nBins; ++k) {
          const double qNext = t.Q((k + 1) * c.binNs - ti);
          sig[k] += arrG[i] * (qNext - qPrev) / c.binNs;  // [e/ns]
          qPrev = qNext;
        }
      }
      if (arrT.empty()) {
        tFirst = tMedian = NAN;
        std::fill(tCfd.begin(), tCfd.end(), NAN);
        std::fill(peak.begin(), peak.end(), 0.);
      } else {
        std::vector<double> srt = arrT;
        std::sort(srt.begin(), srt.end());
        tFirst = srt.front();
        const std::size_t iF = std::min_element(arrT.begin(), arrT.end()) - arrT.begin();
        rFirstE = 10. * rWire(arrX0[iF], arrY0[iF]);
        tMedian = srt[srt.size() / 2];
        for (std::size_t s = 0; s < nShape; ++s) {
          const auto y = LowPass(sig, c.binNs, c.lowpassTauNs[s]);
          tCfd[s] = TimeCFD(y, c.binNs, c.cfdFraction, peak[s]);
          if (ev < c.nWaveformsSaved) {
            wdir->cd();
            TH1D h(Form("wf_d%03.0f_ev%d_lp%zu", d * 1000., ev, s),
                   Form("d=%.2f mm ev %d, low-pass %.1f ns, t_cfd=%.2f ns;t [ns];I [e/ns]",
                        d, ev, c.lowpassTauNs[s], tCfd[s]),
                   static_cast<int>(nBins), 0., nBins * c.binNs);
            for (std::size_t k = 0; k < nBins; ++k) h.SetBinContent(k + 1, y[k]);
            h.Write();
            fout.cd();
          }
        }
        sumC.push_back(tCfd[0]);
        sumF.push_back(tFirst);
      }
      tree.Fill();
    }
    auto ms = [](const std::vector<double>& v, double& m, double& r) {
      m = r = NAN;
      if (v.empty()) return;
      double s = 0., s2 = 0.;
      for (double x : v) { s += x; s2 += x * x; }
      m = s / v.size();
      r = std::sqrt(std::max(0., s2 / v.size() - m * m));
    };
    double mF, rF, mC, rC;
    ms(sumF, mF, rF);
    ms(sumC, mC, rC);
    const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << std::fixed << std::setprecision(2) << std::setw(8) << d << std::setw(8)
              << sumC.size() << std::setw(8) << "" << std::setw(10) << mF << std::setw(8) << rF
              << std::setw(12) << mC << std::setw(8) << rC << "   (" << std::setprecision(0) << el
              << " s)\n" << std::flush;
    tree.AutoSave("SaveSelf");
  }
  fout.cd();
  tree.Write("", TObject::kOverwrite);
  fout.Close();
  std::cout << "Wrote " << rootPath << "\n";
  return 0;
}
