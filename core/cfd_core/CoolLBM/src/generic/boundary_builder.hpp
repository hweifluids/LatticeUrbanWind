#pragma once

#include "deck.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace coollbm::solver {
class Solver;
}

namespace coollbm::generic {

struct BoundarySetupSummary {
    // Bitmask matching runtime_kernels.cu coollbm_update_free_slip_boundaries:
    // bit 0: -x (west), bit 1: +x (east), bit 2: -y (south), bit 3: +y (north),
    // bit 4: -z (bottom), bit 5: +z (top).
    std::uint32_t free_slip_face_mask = 0u;
    int temperature_outlet_face = 0; // 0=none, 1=west, 2=east, 3=south, 4=north
    std::string downstream_bc_token; // "-x", "+x", "-y", "+y", or ""
    bool has_prescribed_temperature_bc = false;
};

// Configures solver-level damping layers (buffer nudging / top sponge) and
// Coriolis rotation through coollbm_core's structured configuration API.
bool configure_damping_and_coriolis(const CoolLBMDeck& deck,
                                    BoundarySetupSummary& summary,
                                    std::string& error);

// Initializes solver rho/u/T/flags from [initial] and applies all six outer
// face boundaries from [boundaries.*]. Must be called after geometry
// voxelization so outer boundaries take precedence on domain faces (while
// preserving solid interior cells).
bool apply_initial_and_boundaries(coollbm::solver::Solver& solver,
                                  const CoolLBMDeck& deck,
                                  BoundarySetupSummary& summary,
                                  std::string& error);

} // namespace coollbm::generic
