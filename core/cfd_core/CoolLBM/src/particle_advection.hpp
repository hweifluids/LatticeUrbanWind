#pragma once

#include "particle_advection_config.hpp"

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace coollbm::solver {
class Solver;
}

namespace coollbm {

struct ParticleAdvectionGeometry {
    // Physical coordinate of global lattice sample (0,0,0).  x/y use the
    // case's metric STL coordinates; z uses the same rebased global datum as
    // culbm_output_global_* (it is not local AGL).
    std::array<double, 3u> lattice_origin_m{};
    double spacing_m = 0.0;
};

struct NestedParticleAdvectionLevel {
    coollbm::solver::Solver* solver = nullptr;
    std::uint32_t ratio_to_coarse = 1u;
    std::uint32_t physical_first_z = 0u;
    std::uint32_t physical_end_z = 0u;
    std::uint32_t lower_ghost_z = 0u;
    std::uint32_t upper_ghost_z = 0u;
    double spacing_m = 0.0;
    double z_begin_agl_m = 0.0;
    double z_end_agl_m = 0.0;
    // Physical coordinate of this level's lattice sample (0,0,0), using the
    // exact same global SI datum as NestedRun physical output.
    std::array<double, 3u> lattice_origin_m{};
    std::string label;
};

// GPU storage owned by the independent particle-advection runtime.  The MiB
// estimate follows the GPU layer's per-allocation ceil accounting so mesh fitting
// and the allocator use the same convention.  automatic_release_slots is the
// number of release events, not the number of particles.
std::uint64_t particle_advection_gpu_memory_bytes_per_device(
    std::uint64_t particle_slots,
    std::uint64_t local_lbm_cells,
    std::uint64_t automatic_release_slots = 0u);
std::uint64_t particle_advection_gpu_memory_mb_per_device(
    std::uint64_t particle_slots,
    std::uint64_t local_lbm_cells,
    std::uint64_t automatic_release_slots = 0u);

class ParticleAdvection {
public:
    ParticleAdvection(
        coollbm::solver::Solver& solver,
        particle_advection::Config config,
        ParticleAdvectionGeometry geometry,
        std::uint64_t total_steps,
        std::filesystem::path case_directory,
        std::filesystem::path output_directory,
        std::string output_stem);
    ~ParticleAdvection();

    ParticleAdvection(const ParticleAdvection&) = delete;
    ParticleAdvection& operator=(const ParticleAdvection&) = delete;

    void initialize();
    // Call after a solver pre-step hook changes the t_n flow state and before
    // the corresponding LBM step. This keeps RK stage-time interpolation
    // consistent with dynamic CUDA boundary forcing.
    void refresh_velocity_before_lbm_step();
    void advance_after_lbm_step(std::uint64_t step_begin);
    bool write_snapshot_if_due(std::uint64_t step, bool force = false);

    std::uint64_t particle_count() const;
    std::uint64_t migrated_particles() const;

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

// Vertically nested Lagrangian particle advection across 2-level (1x/2x) or
// 3-level (1x/2x/4x) CUDA nested hierarchies. Levels are supplied in scheduler
// order (coarsest sky slab first, finest ground slab last). Each coarse LBM
// step is integrated in `common_finest_ratio` synchronized substeps so all
// levels obey CFL <= 1 and seamlessly transfer particles across both vertical
// nesting interfaces and horizontal multi-GPU subdomain seams.
class NestedParticleAdvection {
public:
    NestedParticleAdvection(
        std::vector<NestedParticleAdvectionLevel> levels,
        particle_advection::Config config,
        double coarse_dt_s,
        std::uint64_t total_coarse_steps,
        std::filesystem::path case_directory,
        std::filesystem::path output_directory,
        std::string output_stem);
    ~NestedParticleAdvection();

    NestedParticleAdvection(const NestedParticleAdvection&) = delete;
    NestedParticleAdvection& operator=(const NestedParticleAdvection&) = delete;

    void initialize();
    void refresh_velocity_before_coarse_step();
    void advance_after_coarse_step(std::uint64_t coarse_step_begin);
    bool write_snapshot_if_due(std::uint64_t coarse_step, bool force = false);

    std::uint64_t particle_count() const;
    std::uint64_t migrated_particles() const;
    std::uint64_t level_migrated_particles() const;
    std::uint32_t substeps_per_coarse_step() const;
    double substep_dt_s() const;

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace coollbm
