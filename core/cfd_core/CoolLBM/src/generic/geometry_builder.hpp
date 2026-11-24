#pragma once

#include "deck.hpp"
#include "core/mesh.hpp"

#include <memory>
#include <string>
#include <vector>

namespace coollbm::solver {
class Solver;
}

namespace coollbm::generic {

struct BuiltGeometryItem {
    const GeometrySpec* spec = nullptr;
    std::unique_ptr<Mesh> mesh_lu; // triangle mesh in coarse lattice coordinates
    float3 center_lu{};
    float3 velocity_lu{};
    float3 angular_velocity_lu{};
    uchar cell_flag = CELL_SOLID;
    bool use_surface_ibm = false;
};

struct BuiltGeometrySet {
    std::vector<BuiltGeometryItem> items;
    // Combined solid mesh in coarse lattice coordinates (used by vertical nesting
    // common-finest rasterization and SurfaceIBM marker generation).
    std::unique_ptr<Mesh> combined_solid_mesh_lu;
    std::unique_ptr<Mesh> combined_ibm_mesh_lu;
};

// Converts physical/deck coordinates into coarse lattice coordinates where
// cell (i,j,k) has center at origin + (i+0.5, j+0.5, k+0.5)*dx -> lattice (i,j,k).
inline float3 phys_to_lattice(const std::array<double, 3>& p,
                              const std::array<double, 3>& origin,
                              const double dx) noexcept {
    return float3(
        static_cast<float>((p[0] - origin[0]) / dx - 0.5),
        static_cast<float>((p[1] - origin[1]) / dx - 0.5),
        static_cast<float>((p[2] - origin[2]) / dx - 0.5));
}

// Builds watertight outward-oriented triangle meshes in coarse lattice
// coordinates for all [[geometry]] entries in `deck`.
bool build_geometries(const CoolLBMDeck& deck,
                      BuiltGeometrySet& out,
                      std::string& error);

// Applies all non-IBM / solid / equilibrium geometries to a uniform solver
// via GPU voxelization (and optional prescribed solid temperature).
void voxelize_geometries(coollbm::solver::Solver& solver,
                         const CoolLBMDeck& deck,
                         const BuiltGeometrySet& geometries);

} // namespace coollbm::generic
