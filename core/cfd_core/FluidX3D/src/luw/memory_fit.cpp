#include "memory_fit.hpp"
#include "lattice_config.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace luw {

namespace {

bool checked_u32_product(const std::uint32_t a, const std::uint32_t b, std::uint32_t& out) {
	const std::uint64_t p = (std::uint64_t)a * (std::uint64_t)b;
	if(p > (std::uint64_t)std::numeric_limits<std::uint32_t>::max()) return false;
	out = (std::uint32_t)p;
	return true;
}

std::uint32_t round_up_multiple(const std::uint32_t value, const std::uint32_t multiple, bool& ok) {
	ok = false;
	if(multiple == 0u) return 0u;
	const std::uint64_t r = ((std::uint64_t)value + (std::uint64_t)multiple - 1ull) / (std::uint64_t)multiple * (std::uint64_t)multiple;
	if(r > (std::uint64_t)std::numeric_limits<std::uint32_t>::max()) return 0u;
	ok = true;
	return (std::uint32_t)r;
}

} // namespace

std::uint64_t nested_hierarchy_vram_required_mb_per_device(
	const VerticalNestingPlan& plan, const std::uint32_t domains_x,
	const std::uint32_t domains_y, const std::uint32_t domains_z) noexcept {
	std::uint64_t total = 0u;
	for(const VerticalNestingLevelPlan& level : plan.levels) {
		const std::uint64_t level_mb = lattice_vram_mib(level.nx, level.ny, level.allocated_nz, domains_x, domains_y, domains_z);
		if(level_mb > std::numeric_limits<std::uint64_t>::max() - total) return std::numeric_limits<std::uint64_t>::max();
		total += level_mb;
	}
	return total;
}

std::uint64_t nested_full_height_raster_vram_required_mb_per_device(
	const VerticalNestingPlan& plan, const std::uint32_t domains_x,
	const std::uint32_t domains_y, const std::uint32_t domains_z) noexcept {
	constexpr std::uint64_t invalid = std::numeric_limits<std::uint64_t>::max();
	if(!plan.valid || plan.levels.empty() || domains_x == 0u || domains_y == 0u || domains_z == 0u ||
	   !(std::isfinite(plan.coarse_dx_si) && plan.coarse_dx_si > 0.0) ||
	   !(std::isfinite(plan.domain_height_agl_si) && plan.domain_height_agl_si >= 0.0)) {
		return invalid;
	}
	const std::uint32_t ratio = plan.levels.front().ratio_to_coarse;
	if(ratio != 2u && ratio != 4u) return invalid;
	std::uint32_t nx = 0u, ny = 0u;
	if(!checked_u32_product(plan.levels.back().nx, ratio, nx) ||
	   !checked_u32_product(plan.levels.back().ny, ratio, ny) ||
	   nx % domains_x != 0u || ny % domains_y != 0u) return invalid;
	const double finest_dx_si = plan.coarse_dx_si / static_cast<double>(ratio);
	const double rows_real = std::ceil(1.0 + plan.domain_height_agl_si / finest_dx_si);
	if(!(std::isfinite(rows_real) && rows_real > 0.0) ||
	   rows_real > static_cast<double>(std::numeric_limits<std::uint32_t>::max())) return invalid;
	bool rounded_ok = false;
	const std::uint32_t nz = round_up_multiple(static_cast<std::uint32_t>(rows_real), domains_z, rounded_ok);
	if(!rounded_ok || nz == 0u) return invalid;
	auto raster_ibm = surface_ibm::get_config();
	raster_ibm.enabled = false;
	const surface_ibm::ScopedConfig geometry_scope(raster_ibm);
	return lattice_vram_mib(nx, ny, nz, domains_x, domains_y, domains_z);
}

} // namespace luw

namespace luw::cases {

uint estimate_particle_advection_extra_mb_per_device(
	const CaseSettings& deck, const uint3& grid,
	const luw::particle_advection::Config* const advection) {
	if(advection == nullptr || !advection->enabled) return 0u;
	const std::uint64_t local_nx = (std::uint64_t)(grid.x / deck.Dx + 2u * (deck.Dx > 1u));
	const std::uint64_t local_ny = (std::uint64_t)(grid.y / deck.Dy + 2u * (deck.Dy > 1u));
	const std::uint64_t local_nz = (std::uint64_t)(grid.z / deck.Dz + 2u * (deck.Dz > 1u));
	const std::uint64_t local_cells = local_nx * local_ny * local_nz;
	const std::uint64_t release_slots = advection->mode == luw::particle_advection::Mode::Automatic ? advection->max_particles : 0u;
	const std::uint64_t memory_mb = luw::particle_advection::gpu_memory_mb_per_device(advection->max_particles, local_cells, release_slots);
	return (uint)std::min<std::uint64_t>(memory_mb, std::numeric_limits<uint>::max());
}

ProjectGpuMemoryEstimate estimate_project_gpu_memory_from_grid(
	const CaseSettings& deck, const uint3& grid,
	const luw::particle_advection::Config* const advection) {
	ProjectGpuMemoryEstimate estimate;
	estimate.grid = grid;
	estimate.core_per_device_mb = (uint)luw::lattice_vram_mib(grid.x, grid.y, grid.z, deck.Dx, deck.Dy, deck.Dz);
	const std::uint64_t extra_mb =
		(std::uint64_t)bc::estimate_vk_inlet_extra_mb_per_device(deck.vk_inlet_settings, grid.x, grid.y, grid.z) +
		(std::uint64_t)estimate_particle_advection_extra_mb_per_device(deck, grid, advection);
	estimate.extra_per_device_mb = (uint)std::min<std::uint64_t>(extra_mb, std::numeric_limits<uint>::max());
	const std::uint64_t total_mb = (std::uint64_t)estimate.core_per_device_mb + extra_mb;
	estimate.total_per_device_mb = (uint)std::min<std::uint64_t>(total_mb, std::numeric_limits<uint>::max());
	const std::uint64_t domain_count = (std::uint64_t)deck.Dx * (std::uint64_t)deck.Dy * (std::uint64_t)deck.Dz;
	const std::uint64_t project_mb = (domain_count != 0u && total_mb > std::numeric_limits<std::uint64_t>::max() / domain_count)
		? std::numeric_limits<std::uint64_t>::max() : total_mb * domain_count;
	estimate.total_project_mb = (uint)std::min<std::uint64_t>(project_mb, std::numeric_limits<uint>::max());
	return estimate;
}

ProjectGpuMemoryEstimate estimate_project_gpu_memory_from_cell_size(
	const CaseSettings& deck, const float cell_size_m,
	const std::vector<float>& nesting_heights_agl_si,
	const luw::particle_advection::Config* const advection,
	const std::uint64_t voxelization_transient_mb) {
	const float safe_cell_m = fmax(cell_size_m, 1.0e-6f);
	ProjectGpuMemoryEstimate estimate;
	estimate.grid.x = (uint)std::max(1, (int)(deck.si_size.x / safe_cell_m + 0.5f));
	estimate.grid.y = (uint)std::max(1, (int)(deck.si_size.y / safe_cell_m + 0.5f));
	const uint Nz_cells_core = (uint)std::max(1, (int)(deck.si_size.z / safe_cell_m + 0.5f));
	estimate.top_sponge_grid_extend = deck.enable_top_sponge && deck.sponge_tau_s > 0.0f && deck.sponge_ref_mode == 0 && Nz_cells_core > 2u;
	estimate.sponge_cells = estimate.top_sponge_grid_extend ? (uint)std::max(1, (int)std::lround(deck.sponge_thickness_m / safe_cell_m)) : 0u;
	estimate.grid.z = Nz_cells_core + estimate.sponge_cells;

	ProjectGpuMemoryEstimate projected = estimate_project_gpu_memory_from_grid(deck, estimate.grid, advection);
	projected.top_sponge_grid_extend = estimate.top_sponge_grid_extend;
	projected.sponge_cells = estimate.sponge_cells;
	const std::uint64_t uniform_voxel_peak_mb =
		voxelization_transient_mb > std::numeric_limits<std::uint64_t>::max() - projected.core_per_device_mb
			? std::numeric_limits<std::uint64_t>::max()
			: (std::uint64_t)projected.core_per_device_mb + voxelization_transient_mb;
	if(uniform_voxel_peak_mb > projected.total_per_device_mb) {
		projected.total_per_device_mb = (uint)std::min<std::uint64_t>(uniform_voxel_peak_mb, std::numeric_limits<uint>::max());
		projected.extra_per_device_mb = (uint)std::min<std::uint64_t>(uniform_voxel_peak_mb - projected.core_per_device_mb, std::numeric_limits<uint>::max());
		const std::uint64_t domain_count = (std::uint64_t)deck.Dx * (std::uint64_t)deck.Dy * (std::uint64_t)deck.Dz;
		const std::uint64_t project_peak_mb = (domain_count != 0u && uniform_voxel_peak_mb > std::numeric_limits<std::uint64_t>::max() / domain_count)
			? std::numeric_limits<std::uint64_t>::max() : uniform_voxel_peak_mb * domain_count;
		projected.total_project_mb = (uint)std::min<std::uint64_t>(project_peak_mb, std::numeric_limits<uint>::max());
	}
	if(!nesting_heights_agl_si.empty() && nesting_heights_agl_si.size() <= 2u &&
	   estimate.grid.x > 0u && estimate.grid.y > 0u && deck.si_size.y > 0.0f) {
		const double coarse_dx_si = (double)deck.si_size.y / (double)estimate.grid.y;
		const uint compact_rows = deck.z_si_offset > 0.0f
			? (uint)std::floor((double)deck.z_si_offset * (double)estimate.grid.y / (double)deck.si_size.y + 1.0E-4) : 0u;
		const uint compact_nz = estimate.grid.z > compact_rows ? estimate.grid.z - compact_rows : 1u;
		const double highest_interface = (double)nesting_heights_agl_si.back();
		const double domain_height_si = std::max((double)(compact_nz > 0u ? compact_nz - 1u : 0u) * coarse_dx_si,
		                                         highest_interface + 2.0 * coarse_dx_si);
		const std::array<uint, 3u> ratios = nesting_heights_agl_si.size() == 1u
			? std::array<uint, 3u>{2u, 1u, 0u} : std::array<uint, 3u>{4u, 2u, 1u};
		const std::array<double, 4u> bounds = nesting_heights_agl_si.size() == 1u
			? std::array<double, 4u>{0.0, (double)nesting_heights_agl_si[0], domain_height_si, domain_height_si}
			: std::array<double, 4u>{0.0, (double)nesting_heights_agl_si[0], (double)nesting_heights_agl_si[1], domain_height_si};
		const std::size_t level_count = nesting_heights_agl_si.size() + 1u;
		std::uint64_t core_mb = 0u, extra_mb = 0u;
		for(std::size_t level = 0u; level < level_count; ++level) {
			const uint ratio = ratios[level];
			const double level_dx = coarse_dx_si / (double)ratio;
			const double thickness = std::max(0.0, bounds[level + 1u] - bounds[level]);
			const uint physical_nz = (uint)std::max(2.0, std::ceil(thickness / level_dx - 1.0E-9));
			const uint level_nx = estimate.grid.x * ratio;
			const uint level_ny = estimate.grid.y * ratio;
			const uint level_nz = physical_nz + 2u;
			core_mb += luw::lattice_vram_mib(level_nx, level_ny, level_nz, deck.Dx, deck.Dy, deck.Dz);
			extra_mb += bc::estimate_vk_inlet_extra_mb_per_device(deck.vk_inlet_settings, level_nx, level_ny, level_nz);
			extra_mb += estimate_particle_advection_extra_mb_per_device(deck, uint3(level_nx, level_ny, level_nz), advection);
		}
		std::uint64_t raster_core_mb = std::numeric_limits<std::uint64_t>::max();
		const std::uint64_t finest_ratio = ratios[0];
		const std::uint64_t raster_nx64 = (std::uint64_t)estimate.grid.x * finest_ratio;
		const std::uint64_t raster_ny64 = (std::uint64_t)estimate.grid.y * finest_ratio;
		const double finest_dx_si = coarse_dx_si / (double)finest_ratio;
		const double raster_rows_real = std::ceil(1.0 + domain_height_si / finest_dx_si);
		if(raster_nx64 <= std::numeric_limits<uint>::max() && raster_ny64 <= std::numeric_limits<uint>::max() &&
		   std::isfinite(raster_rows_real) && raster_rows_real > 0.0 &&
		   raster_rows_real <= (double)std::numeric_limits<uint>::max()) {
			const std::uint64_t raster_rows = (std::uint64_t)raster_rows_real;
			const std::uint64_t raster_nz64 = (raster_rows + (std::uint64_t)deck.Dz - 1u) / (std::uint64_t)deck.Dz * (std::uint64_t)deck.Dz;
			if(raster_nz64 <= std::numeric_limits<uint>::max()) {
				raster_core_mb = luw::lattice_vram_mib((uint)raster_nx64, (uint)raster_ny64, (uint)raster_nz64, deck.Dx, deck.Dy, deck.Dz);
			}
		}
		const std::uint64_t hierarchy_total_mb = extra_mb > std::numeric_limits<std::uint64_t>::max() - core_mb
			? std::numeric_limits<std::uint64_t>::max() : core_mb + extra_mb;
		const std::uint64_t raster_peak_mb = voxelization_transient_mb > std::numeric_limits<std::uint64_t>::max() - raster_core_mb
			? std::numeric_limits<std::uint64_t>::max() : raster_core_mb + voxelization_transient_mb;
		const std::uint64_t construction_peak_mb = std::max(hierarchy_total_mb, std::max(raster_peak_mb, uniform_voxel_peak_mb));
		const std::uint64_t peak_extra_mb = construction_peak_mb >= core_mb ? construction_peak_mb - core_mb : std::numeric_limits<std::uint64_t>::max();
		const auto clamp_mb = [](const std::uint64_t value) { return (uint)std::min<std::uint64_t>(value, std::numeric_limits<uint>::max()); };
		projected.core_per_device_mb = clamp_mb(core_mb);
		projected.extra_per_device_mb = clamp_mb(peak_extra_mb);
		projected.total_per_device_mb = clamp_mb(construction_peak_mb);
		const std::uint64_t domain_count = (std::uint64_t)deck.Dx * (std::uint64_t)deck.Dy * (std::uint64_t)deck.Dz;
		projected.total_project_mb = clamp_mb((domain_count != 0u && construction_peak_mb > std::numeric_limits<std::uint64_t>::max() / domain_count)
			? std::numeric_limits<std::uint64_t>::max() : construction_peak_mb * domain_count);
	}
	return projected;
}

uint usable_gpu_memory_request_mb(const uint target_mb) {
	constexpr uint fit_reserve_mb = 512u;
	return target_mb > fit_reserve_mb ? target_mb - fit_reserve_mb : target_mb * 9u / 10u;
}

float fit_cell_size_to_gpu_memory_request(
	const CaseSettings& deck, const uint target_mb,
	const std::vector<float>& nesting_heights_agl_si,
	const luw::particle_advection::Config* const advection,
	const std::uint64_t voxelization_transient_mb) {
	if(target_mb == 0u) return 20.0f;
	const uint usable_target_mb = usable_gpu_memory_request_mb(target_mb);
	float fit_cell_m = fmax(fmax(deck.si_size.x, deck.si_size.y), deck.si_size.z + fmax(deck.sponge_thickness_m, 0.0f));
	fit_cell_m = fmax(fit_cell_m, 1.0f);
	ProjectGpuMemoryEstimate fit_estimate = estimate_project_gpu_memory_from_cell_size(deck, fit_cell_m, nesting_heights_agl_si, advection, voxelization_transient_mb);
	for(int i = 0; i < 32 && fit_estimate.total_per_device_mb > usable_target_mb; ++i) {
		fit_cell_m *= 2.0f;
		fit_estimate = estimate_project_gpu_memory_from_cell_size(deck, fit_cell_m, nesting_heights_agl_si, advection, voxelization_transient_mb);
	}
	float overflow_cell_m = fit_cell_m * 0.5f;
	ProjectGpuMemoryEstimate overflow_estimate = estimate_project_gpu_memory_from_cell_size(deck, overflow_cell_m, nesting_heights_agl_si, advection, voxelization_transient_mb);
	for(int i = 0; i < 64 && overflow_cell_m > 1.0e-6f && overflow_estimate.total_per_device_mb <= usable_target_mb; ++i) {
		fit_cell_m = overflow_cell_m;
		fit_estimate = overflow_estimate;
		overflow_cell_m *= 0.5f;
		overflow_estimate = estimate_project_gpu_memory_from_cell_size(deck, overflow_cell_m, nesting_heights_agl_si, advection, voxelization_transient_mb);
	}
	for(int i = 0; i < 48; ++i) {
		const float mid_cell_m = 0.5f * (overflow_cell_m + fit_cell_m);
		const ProjectGpuMemoryEstimate mid_estimate = estimate_project_gpu_memory_from_cell_size(deck, mid_cell_m, nesting_heights_agl_si, advection, voxelization_transient_mb);
		if(mid_estimate.total_per_device_mb <= usable_target_mb) {
			fit_cell_m = mid_cell_m;
			fit_estimate = mid_estimate;
		} else {
			overflow_cell_m = mid_cell_m;
			overflow_estimate = mid_estimate;
		}
	}
	return fit_cell_m;
}

} // namespace luw::cases
