#pragma once

#include "settings.hpp"
#include "nested_grid_plan.hpp"

#include <cstdint>
#include <vector>

namespace luw {

std::uint64_t nested_hierarchy_vram_required_mb_per_device(
	const VerticalNestingPlan& plan, std::uint32_t domains_x, std::uint32_t domains_y, std::uint32_t domains_z) noexcept;

std::uint64_t nested_full_height_raster_vram_required_mb_per_device(
	const VerticalNestingPlan& plan, std::uint32_t domains_x, std::uint32_t domains_y, std::uint32_t domains_z) noexcept;

} // namespace luw

namespace luw::cases {

struct ProjectGpuMemoryEstimate {
	uint3 grid = uint3(1u);
	uint core_per_device_mb = 0u;
	uint extra_per_device_mb = 0u;
	uint total_per_device_mb = 0u;
	uint total_project_mb = 0u;
	bool top_sponge_grid_extend = false;
	uint sponge_cells = 0u;
};

uint estimate_particle_advection_extra_mb_per_device(
	const CaseSettings& deck, const uint3& grid,
	const luw::particle_advection::Config* advection);

ProjectGpuMemoryEstimate estimate_project_gpu_memory_from_grid(
	const CaseSettings& deck, const uint3& grid,
	const luw::particle_advection::Config* advection = nullptr);

ProjectGpuMemoryEstimate estimate_project_gpu_memory_from_cell_size(
	const CaseSettings& deck, float cell_size_m,
	const std::vector<float>& nesting_heights_agl_si = {},
	const luw::particle_advection::Config* advection = nullptr,
	std::uint64_t voxelization_transient_mb = 0u);

uint usable_gpu_memory_request_mb(uint target_mb);

float fit_cell_size_to_gpu_memory_request(
	const CaseSettings& deck, uint target_mb,
	const std::vector<float>& nesting_heights_agl_si = {},
	const luw::particle_advection::Config* advection = nullptr,
	std::uint64_t voxelization_transient_mb = 0u);

} // namespace luw::cases
