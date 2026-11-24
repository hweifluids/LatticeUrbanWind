#include "surface_ibm_kernels.hpp"

namespace coollbm::surface_ibm {

std::string surface_ibm_cuda_source() {
    std::string source;
    source.reserve(20657u);
#include "coollbm_surface_ibm_kernels.inc"
    return source;
}

} // namespace coollbm::surface_ibm
