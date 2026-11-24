#include "particle_advection_kernels.hpp"

namespace coollbm {

std::string particle_advection_cuda_source() {
    std::string source;
    source.reserve(49152u);
#include "coollbm_particle_advection_kernels.inc"
    return source;
}

} // namespace coollbm
