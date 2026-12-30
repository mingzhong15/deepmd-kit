// SPDX-License-Identifier: LGPL-3.0-or-later
#include "compute_deepmd_thermo.h"

#include "error.h"
#include "force.h"
#include "update.h"

using namespace LAMMPS_NS;

ComputeDeepmdThermo::ComputeDeepmdThermo(LAMMPS* lmp, int narg, char** arg)
    : Compute(lmp, narg, arg), pair(nullptr) {
  if (narg != 4) {
    error->all(FLERR, "Illegal compute deepmd/thermo command");
  }

  std::string keyword = arg[3];
  if (keyword == "free_energy") {
    thermo_type = FREE_ENERGY;
  } else if (keyword == "ele_entropy") {
    thermo_type = ELE_ENTROPY;
  } else if (keyword == "internal_energy") {
    thermo_type = INTERNAL_ENERGY;
  } else if (keyword == "ele_heat_capacity") {
    thermo_type = ELE_HEAT_CAPACITY;
  } else {
    error->all(FLERR,
               "Illegal compute deepmd/thermo command: unknown keyword "
               "argument. Must be one of: free_energy, ele_entropy, "
               "internal_energy, ele_heat_capacity");
  }

  scalar_flag = 1;
  extscalar = 1;
  timeflag = 1;
}

void ComputeDeepmdThermo::init() {
  pair = dynamic_cast<PairDeepMD*>(force->pair);
  if (!pair || igroup != 0) {
    error->all(FLERR, "deepmd/thermo requires pair_style deepmd and group all");
  }
  pair->request_thermo();
}

double ComputeDeepmdThermo::compute_scalar() {
  invoked_scalar = update->ntimestep;
  scalar = pair->thermo_value(thermo_type);
  return scalar;
}
