// make_gas_table — generate a Magboltz gas table for a two-component mixture.
//
// Usage:
//   make_gas_table <gas1> <frac1_pct> <gas2> <out.gas>
//                  [emin_Vcm=100] [emax_Vcm=400000] [npoints=20] [ncoll=2]
//                  [T_K=293.15] [P_Torr=760] [max_e_eV=2000]
// Example (TGC timing study):
//   make_gas_table co2 55 nC5H12 gas/co2_55_nc5h12_45.gas
//
// Writes the table only at the end; the run is single-threaded and can take hours
// for fields above ~100 kV/cm. Run it detached (nohup/setsid).
#include <cstdlib>
#include <iostream>
#include <string>

#include "Garfield/MediumMagboltz.hh"

int main(int argc, char** argv) {
  if (argc < 5) {
    std::cerr << "usage: make_gas_table gas1 frac1_pct gas2 out.gas [emin emax n ncoll T P maxE]\n";
    return 1;
  }
  const std::string g1 = argv[1];
  const double f1 = std::atof(argv[2]);
  const std::string g2 = argv[3];
  const std::string out = argv[4];
  const double emin = argc > 5 ? std::atof(argv[5]) : 100.;
  const double emax = argc > 6 ? std::atof(argv[6]) : 400000.;
  const int n = argc > 7 ? std::atoi(argv[7]) : 20;
  const int ncoll = argc > 8 ? std::atoi(argv[8]) : 2;
  const double T = argc > 9 ? std::atof(argv[9]) : 293.15;
  const double P = argc > 10 ? std::atof(argv[10]) : 760.;
  const double maxE = argc > 11 ? std::atof(argv[11]) : 2000.;

  Garfield::MediumMagboltz gas;
  if (!gas.SetComposition(g1, f1, g2, 100. - f1)) {
    std::cerr << "SetComposition failed\n";
    return 2;
  }
  gas.SetTemperature(T);
  gas.SetPressure(P);
  gas.SetMaxElectronEnergy(maxE);
  gas.SetFieldGrid(emin, emax, n, true);
  std::cout << "Generating " << g1 << "/" << g2 << " " << f1 << "/" << 100. - f1
            << " table: " << n << " points " << emin << "-" << emax
            << " V/cm, ncoll=" << ncoll << "\n" << std::flush;
  gas.GenerateGasTable(ncoll, true);
  gas.WriteGasFile(out);
  std::cout << "Wrote " << out << "\n";
  return 0;
}
