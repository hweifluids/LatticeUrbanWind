#include "kernel.hpp"
#include "particle_advection_kernels.hpp"
#include "../surface_ibm_kernels.hpp"

string get_cuda_kernel_source() {
    string source;
    source.reserve(262000u);
    source += '\n';
#include "coollbm_lbm_kernels.inc"
#include "coollbm_runtime_kernels.inc"
    source += coollbm::particle_advection_cuda_source();
    source += coollbm::surface_ibm::surface_ibm_cuda_source();
    return source;
}
