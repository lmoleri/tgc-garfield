// electron_arrival — drift-time distribution of single electrons started in the wire plane.
//
// Each electron starts at y = 0 (the plane of the wires), z = 0, at a distance d from
// the reference wire towards its neighbour. d is drawn uniformly from the wire surface
// (+d_min) to d_max (default half the pitch). The electron is drifted with AvalancheMC
// (gas-table diffusion, no multiplication, attachment off as in tgc_timing), and its
// arrival time and the wire it reaches are recorded.
//
// The geometry, gas and drift settings are read from the same JSON as tgc_timing
// (geometry.*, gas.*, drift.*).
//
// Usage (run from projects/tgc/timing):
//   ./build/electron_arrival --config config/timing_sr90_2000V.json --out results/arrival_2000V
//        [--n 20000] [--dmin-um 1] [--dmax-mm 0.9] [--seed 1]
// Output: <out>/arrival.csv with columns d_mm, t_ns, wire, status, x_end_cm, y_end_cm.
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <string>

#include <TRandom.h>

#include "Garfield/AvalancheMC.hh"
#include "Garfield/ComponentAnalyticField.hh"
#include "Garfield/MediumMagboltz.hh"
#include "Garfield/Random.hh"
#include "Garfield/RandomEngineRoot.hh"
#include "Garfield/Sensor.hh"
#include "nlohmann/json.hpp"

using namespace Garfield;
namespace fs = std::filesystem;

int main(int argc, char** argv) {
  std::string cfgPath = "config/timing_sr90_2000V.json", out = "results/arrival";
  long n = 20000;
  double dminUm = 1., dmaxMm = -1.;
  unsigned long seed = 1;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() { return std::string(argv[++i]); };
    if (a == "--config") cfgPath = next();
    else if (a == "--out") out = next();
    else if (a == "--n") n = std::stol(next());
    else if (a == "--dmin-um") dminUm = std::stod(next());
    else if (a == "--dmax-mm") dmaxMm = std::stod(next());
    else if (a == "--seed") seed = std::stoul(next());
    else { std::cerr << "unknown arg " << a << "\n"; return 1; }
  }
  std::ifstream f(cfgPath);
  const nlohmann::json j = nlohmann::json::parse(f, nullptr, true, true);
  const auto& g = j["geometry"];
  const double pitch = g.value("wire_pitch_cm", 0.18), diamUm = g.value("wire_diameter_um", 50.);
  const double gap = g.value("gap_cm", 0.14), V = g.value("wire_voltage_V", 2000.);
  const int nW = g.value("n_wires", 10), ref = g.value("reference_wire", 5);
  const auto& gs = j["gas"];
  const auto& dr = j["drift"];
  const double stepUm = dr.value("step_um", 2.), tolUm = dr.value("arrival_tolerance_um", 3.);
  if (dmaxMm <= 0.) dmaxMm = 5. * pitch;  // half pitch in mm
  fs::create_directories(out);

  RandomEngineRoot eng;
  eng.SetSeed(seed);
  Random::SetEngine(eng);
  gRandom->SetSeed(seed);
  std::mt19937_64 rng(seed + 17);

  MediumMagboltz gas;
  gas.LoadGasFile(gs.value("gas_file", std::string()));
  gas.SetTemperature(gs.value("temperature_K", 293.15));
  gas.SetPressure(gs.value("pressure_Torr", 760.));
  if (gs.value("enable_penning", true)) gas.EnablePenningTransfer();

  ComponentAnalyticField cmp;
  cmp.SetMedium(&gas);
  cmp.AddPlaneY(-gap, 0., "cathode");
  cmp.AddPlaneY(+gap, 0., "cathode_top");
  auto wx = [&](int i) { return (i - (nW - 1) / 2.) * pitch; };
  for (int i = 0; i < nW; ++i) cmp.AddWire(wx(i), 0., diamUm * 1e-4, V, "anode");
  Sensor sensor;
  sensor.AddComponent(&cmp);
  const double xHalf = ((nW - 1) / 2. + 1.) * pitch;
  sensor.SetArea(-xHalf, -gap, -0.5, xHalf, gap, 0.5);

  AvalancheMC drift(&sensor);
  drift.SetDistanceSteps(stepUm * 1e-4);
  drift.EnableDiffusion(dr.value("diffusion", true));
  drift.EnableAttachment(dr.value("attachment", false));
  drift.EnableSignalCalculation(false);

  const double a = 0.5e-4 * diamUm;
  const double xRef = wx(ref);
  std::uniform_real_distribution<double> ud(a + dminUm * 1e-4, dmaxMm * 0.1);
  std::ofstream csv(fs::path(out) / "arrival.csv");
  csv << "d_mm,t_ns,wire,status,x_end_cm,y_end_cm\n";
  std::cout << "V = " << V << " V, d uniform in [" << (a + dminUm * 1e-4) * 10. << ", "
            << dmaxMm << "] mm from the wire centre, " << n << " electrons\n";
  long nArr = 0;
  for (long k = 0; k < n; ++k) {
    const double dCm = ud(rng);
    drift.DriftElectron(xRef + dCm, 0., 0., 0.);
    const auto& eps = drift.GetElectrons();
    if (eps.empty() || eps[0].path.empty()) continue;
    const auto& p = eps[0].path.back();
    const int iw = static_cast<int>(std::lround(p.x / pitch + (nW - 1) / 2.));
    bool ok = iw >= 0 && iw < nW && std::hypot(p.x - wx(iw), p.y) <= a + tolUm * 1e-4;
    if (ok) ++nArr;
    csv << dCm * 10. << "," << (ok ? p.t : NAN) << "," << (ok ? iw : -1) << "," << eps[0].status
        << "," << p.x << "," << p.y << "\n";
    if ((k + 1) % 2000 == 0) std::cout << "  " << k + 1 << "/" << n << std::endl;
  }
  std::cout << "Arrived at a wire: " << nArr << "/" << n << "\nWrote " << out << "/arrival.csv\n";
  return 0;
}
