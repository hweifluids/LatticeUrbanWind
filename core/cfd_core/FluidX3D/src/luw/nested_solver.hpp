#pragma once

#include "memory_fit.hpp"
#include "nested_grid_plan.hpp"
#include "nested_runtime.hpp"

#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <vector>

class LBM;
struct Mesh;

namespace luw {

constexpr bool is_internal_nested_ghost_row(
	const std::uint32_t z,
	const std::uint32_t lower_ghost_z,
	const std::uint32_t upper_ghost_z,
	const bool is_finest_ground_level,
	const bool is_coarsest_sky_level) noexcept {
	return (z == lower_ghost_z && !is_finest_ground_level) ||
	       (z == upper_ghost_z && !is_coarsest_sky_level);
}

struct NestedSeedState {
	std::uint32_t nx = 0u;
	std::uint32_t ny = 0u;
	std::uint32_t nz = 0u;
	std::vector<float> rho;
	std::vector<float> ux;
	std::vector<float> uy;
	std::vector<float> uz;
	std::vector<float> temperature;
	std::vector<unsigned char> flags;

	std::uint64_t cell_count() const noexcept;
	bool valid() const noexcept;
};

struct NestedLbmPhysics {
	float coarse_nu = 0.0f;
	float coarse_alpha = 0.0f;
	float beta = 0.0f;
	float coarse_buoyancy_gx = 0.0f;
	float coarse_buoyancy_gy = 0.0f;
	float coarse_buoyancy_gz = 0.0f;
	int temperature_outlet_face = 0;
	float coarse_omega_x = 0.0f;
	float coarse_omega_y = 0.0f;
	float coarse_omega_z = 0.0f;
	double coarse_dt_si = 0.0;
	std::uint64_t additional_gpu_memory_per_device_mb = 0u;
};

struct NestedGeometrySummary {
	std::uint32_t common_finest_ratio = 1u;
	std::uint32_t raster_nx = 0u;
	std::uint32_t raster_ny = 0u;
	std::uint32_t raster_nz = 0u;
	float stl_top_coarse_lbm_z = 0.0f;
	float terrain_top_common_finest_z = 0.0f;
	float compact_base_top_common_finest_z = std::numeric_limits<float>::quiet_NaN();
	std::uint64_t common_finest_solid_cells = 0u;
	std::uint64_t terrain_solid_cells = 0u;
	std::uint64_t compact_base_solid_cells_removed = 0u;
	std::vector<std::uint64_t> solid_cells_per_plan_level;
};

struct NestedCommonFinestTerrain {
	std::uint32_t nx = 0u;
	std::uint32_t ny = 0u;
	std::vector<float> solid_below_z;

	bool valid() const noexcept;
	float highest_solid_z() const noexcept;
};

struct NestedOwnedLbmLevel {
	VerticalNestingLevelPlan plan{};
	std::uint32_t plan_level_index = 0u;
	double surface_ibm_area_si = 0.0;
	std::unique_ptr<LBM> solver;
};

struct NestedVerticalLbm {
	VerticalNestingPlan plan{};
	NestedGeometrySummary geometry{};
	double coarse_dt_si = 0.0;
	std::vector<NestedOwnedLbmLevel> levels;

	std::vector<NestedLbmLevel> make_scheduler_levels() const;
	bool valid() const noexcept;
};

struct NestedStitchedFields {
	std::uint32_t nx = 0u;
	std::uint32_t ny = 0u;
	std::uint32_t nz = 0u;
	float dx_si = 0.0f;
	float origin_z_above_ground_si = 0.0f;
	std::vector<float> rho;
	std::vector<float> u;
	std::vector<float> temperature;
	std::vector<unsigned char> flags;

	std::uint64_t cell_count() const noexcept;
	bool valid() const noexcept;
};

NestedSeedState capture_nested_seed_state(LBM& solver);

bool build_nested_vertical_lbm(const VerticalNestingPlan& plan,
                               const NestedSeedState& seed,
                               const Mesh& transformed_mesh,
                               std::uint32_t domains_x,
                               std::uint32_t domains_y,
                               std::uint32_t domains_z,
                               const NestedLbmPhysics& physics,
                               NestedVerticalLbm& out,
                               std::string& error,
                               const NestedCommonFinestTerrain* terrain = nullptr,
                               float compact_base_top_coarse_lbm = std::numeric_limits<float>::quiet_NaN());

bool stitch_nested_physical_fields(NestedVerticalLbm& nested,
                                   NestedStitchedFields& out,
                                   std::string& error);

} // namespace luw
