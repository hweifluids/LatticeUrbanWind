#pragma once

#include "../utilities.hpp"

namespace luw {

string opencl_c_luw_lbm_kernels();
string opencl_c_luw_runtime_kernels();
string opencl_c_luw_surface_ibm_kernels();
string opencl_c_luw_advection_kernels();

} // namespace luw
