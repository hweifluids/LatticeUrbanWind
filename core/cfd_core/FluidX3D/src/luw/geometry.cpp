#include "geometry.hpp"
#include "console_log.hpp"
#include "context.hpp"
#include "memory_fit.hpp"
#include "physical_output.hpp"
#include "report.hpp"
#include "status_line.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace luw::cases {

using run::now_str;

namespace {

std::uint64_t saturated_add_mb(const std::uint64_t left, const std::uint64_t right) {
	return right > std::numeric_limits<std::uint64_t>::max() - left
		? std::numeric_limits<std::uint64_t>::max() : left + right;
}

} // namespace

std::filesystem::path select_culbm_geometry_candidate(
	const std::filesystem::path& project_directory,
	const std::string& case_name,
	const bool profile_generation) {
	const std::filesystem::path geometry_dir = project_directory / "proj_temp";
	if(!std::filesystem::exists(geometry_dir)) return std::filesystem::path();
	const std::filesystem::path dem_pf_candidate = geometry_dir / (case_name + "_DEM_PF.stl");
	const std::filesystem::path dg_candidate = geometry_dir / (case_name + "_DG.stl");
	if(profile_generation && std::filesystem::exists(dem_pf_candidate) && std::filesystem::is_regular_file(dem_pf_candidate)) {
		return dem_pf_candidate;
	}
	if(std::filesystem::exists(dg_candidate) && std::filesystem::is_regular_file(dg_candidate)) {
		return dg_candidate;
	}
	if(profile_generation) {
		const std::string suffix = "_DEM_PF.stl";
		for(const auto& entry : std::filesystem::directory_iterator(geometry_dir)) {
			if(!entry.is_regular_file()) continue;
			const std::string fn = entry.path().filename().string();
			if(fn.size() >= suffix.size() && fn.substr(fn.size() - suffix.size()) == suffix) return entry.path();
		}
	}
	{
		const std::string suffix = "_DG.stl";
		for(const auto& entry : std::filesystem::directory_iterator(geometry_dir)) {
			if(!entry.is_regular_file()) continue;
			const std::string fn = entry.path().filename().string();
			if(fn.size() >= suffix.size() && fn.substr(fn.size() - suffix.size()) == suffix) return entry.path();
		}
	}
	for(const auto& entry : std::filesystem::directory_iterator(geometry_dir)) {
		if(entry.is_regular_file() && entry.path().extension() == ".stl") return entry.path();
	}
	return std::filesystem::path();
}

void load_case_geometry(CaseContext& ctx) {
	CaseSettings& deck = ctx.deck;
	CaseDomain& domain = ctx.domain;
	CaseGeometry& geometry = ctx.geometry;
	print_section_title("LOADING GEOMETRY AND VOXELIZE");
	print_kv_row("Geometry", "Loading buildings as geometry, meshing...");

	deck.culbm_output_global_requested = deck.culbm_output_global_vtk || deck.culbm_output_global_netcdf || deck.culbm_output_global_vtkhdf;
	deck.culbm_output_agl_requested = deck.culbm_output_agl_vtk || deck.culbm_output_agl_netcdf;
	deck.culbm_output_physical_requested = deck.culbm_output_global_requested || deck.culbm_output_agl_requested;
#if !FLUIDX3D_HAS_VTKHDF
	if(deck.culbm_output_global_vtkhdf) {
		abort_case("| ERROR: VTKHDF output was requested but this FluidX3D build has no HDF5 support. |");
	}
#endif

	{
		const std::filesystem::path project_directory(deck.parent);
		const std::filesystem::path dir = project_directory / "proj_temp";
		if(!std::filesystem::exists(dir)) abort_case("ERROR: directory not found: " + dir.string());
		const std::filesystem::path selected = select_culbm_geometry_candidate(project_directory, deck.caseName, deck.profile_generation);
		if(selected.empty()) abort_case("ERROR: no STL file found under " + dir.string());
		geometry.stl_path = selected.string();
	}
	if(domain.cuda_ground_probe_mesh &&
	   std::filesystem::path(domain.cuda_ground_probe_path).lexically_normal() == std::filesystem::path(geometry.stl_path).lexically_normal()) {
		geometry.mesh.reset(domain.cuda_ground_probe_mesh.release());
	} else if(deck.preloaded_geometry_mesh &&
	          deck.preloaded_geometry_path.lexically_normal() == std::filesystem::path(geometry.stl_path).lexically_normal()) {
		geometry.mesh.reset(deck.preloaded_geometry_mesh.release());
	} else {
		geometry.mesh.reset(read_stl(geometry.stl_path));
	}
	print_kv_row("Time code", "[" + now_str() + "]");
	if(!geometry.mesh) abort_case("ERROR: failed to load STL");

	geometry.voxelization_transient_mb = luw::voxelization_transient_vram_mb_per_device(geometry.mesh->triangle_number);
	geometry.uniform_core_mb = luw::lattice_vram_mib(domain.lbm_N.x, domain.lbm_N.y, domain.lbm_N.z, deck.Dx, deck.Dy, deck.Dz);
	geometry.uniform_voxel_peak_mb = saturated_add_mb(geometry.uniform_core_mb, geometry.voxelization_transient_mb);
	geometry.nested_voxel_peak_mb = domain.cuda_vertical_nesting_plan.enabled
		? saturated_add_mb(domain.nested_full_height_raster_core_mb, geometry.voxelization_transient_mb) : 0u;
	geometry.exact_mesh_peak_mb = std::max((std::uint64_t)domain.gpu_memory_estimate.total_per_device_mb,
	                                       std::max(geometry.uniform_voxel_peak_mb, geometry.nested_voxel_peak_mb));
	if(geometry.exact_mesh_peak_mb > (std::uint64_t)domain.gpu_memory_estimate.total_per_device_mb) {
		domain.gpu_memory_estimate.total_per_device_mb = (uint)std::min<std::uint64_t>(geometry.exact_mesh_peak_mb, std::numeric_limits<uint>::max());
		domain.gpu_memory_estimate.extra_per_device_mb = geometry.exact_mesh_peak_mb >= domain.gpu_memory_estimate.core_per_device_mb
			? (uint)std::min<std::uint64_t>(geometry.exact_mesh_peak_mb - domain.gpu_memory_estimate.core_per_device_mb, std::numeric_limits<uint>::max())
			: std::numeric_limits<uint>::max();
		const std::uint64_t doms = (std::uint64_t)deck.Dx * deck.Dy * deck.Dz;
		const std::uint64_t peak = (doms != 0u && geometry.exact_mesh_peak_mb > std::numeric_limits<std::uint64_t>::max() / doms)
			? std::numeric_limits<std::uint64_t>::max() : geometry.exact_mesh_peak_mb * doms;
		domain.gpu_memory_estimate.total_project_mb = (uint)std::min<std::uint64_t>(peak, std::numeric_limits<uint>::max());
	}
	print_kv_row("GPU STL peak", to_string((ulong)geometry.exact_mesh_peak_mb) + " MB/device (voxel transient " +
		to_string((ulong)geometry.voxelization_transient_mb) + " MB)");
	if(deck.gpu_memory_mesh_control_requested && geometry.exact_mesh_peak_mb > (std::uint64_t)usable_gpu_memory_request_mb(deck.memory)) {
		abort_case("| ERROR: STL-aware GPU peak exceeds the requested per-device budget. |");
	}

	geometry.stl_size_si = geometry.mesh->get_bounding_box_size();
	geometry.stl_min_si = geometry.mesh->pmin;
	geometry.stl_max_si = geometry.mesh->pmax;
	geometry.domain_min_si = float3(
		units.si_x(0.5f - 0.5f * (float)domain.lbm_N.x),
		units.si_x(0.5f - 0.5f * (float)domain.lbm_N.y),
		units.si_x(0.5f - 0.5f * (float)domain.lbm_N.z));
	vtk_origin_shift = geometry.stl_min_si - geometry.domain_min_si - float3(units.si_x(0.5f));
	if(domain.cuda_ground_compaction_active) vtk_origin_shift.z += domain.cuda_ground_trim_si;
	geometry.target_lbm_x = units.x(deck.si_size.x);
	geometry.scale_geom = geometry.target_lbm_x / geometry.stl_size_si.x;
	geometry.mesh->scale(geometry.scale_geom);
	geometry.mesh->translate(float3(0.5f - geometry.mesh->pmin.x, 0.5f - geometry.mesh->pmin.y, 0.5f - geometry.mesh->pmin.z));
	if(domain.cuda_ground_compaction_active) {
		geometry.mesh->translate(float3(0.0f, 0.0f, -(float)domain.cuda_ground_geometry_shift_cells));
		print_kv_row("Compact ground", "geometry shifted down by " + to_string((ulong)domain.cuda_ground_geometry_shift_cells) + " lattice cells");
	}
}

void build_surface_ibm_markers(CaseContext& ctx) {
	const CaseSettings& deck = ctx.deck;
	CaseDomain& domain = ctx.domain;
	CaseGeometry& geometry = ctx.geometry;
	if(!deck.surface_ibm_settings.enabled || domain.cuda_vertical_nesting_plan.enabled) return;

	std::string error;
	if(!luw::surface_ibm::build_surface_ibm_geometry(
		*geometry.mesh, deck.surface_ibm_settings, geometry.surface_ibm_markers, geometry.surface_ibm_geometry_report, error)) {
		abort_case("| ERROR: SurfaceIBM marker construction failed: " + error + " |");
	}
	if(geometry.surface_ibm_markers.empty()) {
		abort_case("| ERROR: SurfaceIBM is enabled, but the transformed STL produced no markers. |");
	}

	const auto fits = [](const float coord, const uint extent) -> bool {
		if(!std::isfinite(coord) || extent < 5u) return false;
		const long long c = (long long)std::floor((double)coord + 0.5);
		return c >= 2ll && c <= (long long)extent - 3ll;
	};
	const auto first_drop = std::remove_if(geometry.surface_ibm_markers.begin(), geometry.surface_ibm_markers.end(),
		[&](const luw::surface_ibm::Marker& m) {
			const float3 s = m.position_lu + deck.surface_ibm_settings.retraction_lu * m.normal;
			return !fits(s.x, domain.lbm_N.x) || !fits(s.y, domain.lbm_N.y) || !fits(s.z, domain.lbm_N.z) ||
			       !fits(m.position_lu.x, domain.lbm_N.x) || !fits(m.position_lu.y, domain.lbm_N.y) || !fits(m.position_lu.z, domain.lbm_N.z);
		});
	geometry.surface_ibm_dropped_external_support = (std::size_t)(geometry.surface_ibm_markers.end() - first_drop);
	geometry.surface_ibm_markers.erase(first_drop, geometry.surface_ibm_markers.end());
	geometry.surface_ibm_active_marker_area_lu2 = 0.0;
	for(const auto& m : geometry.surface_ibm_markers) geometry.surface_ibm_active_marker_area_lu2 += (double)m.area_lu2;
	if(geometry.surface_ibm_markers.empty()) {
		abort_case("| ERROR: SurfaceIBM has no marker with complete in-domain Roma support. |");
	}

	print_kv_row("SurfaceIBM", "direct-forcing / " + string(luw::surface_ibm::delta_kernel_name(deck.surface_ibm_settings.delta_kernel)) +
		", spacing=" + to_string(deck.surface_ibm_settings.marker_spacing_lu, 4u) +
		" lu, iterations=" + to_string((ulong)deck.surface_ibm_settings.forcing_iterations));
	print_kv_row("IBM markers", "active/generated=" + to_string((ulong)geometry.surface_ibm_markers.size()) + "/" +
		to_string((ulong)geometry.surface_ibm_geometry_report.markers) + ", dropped outer support=" +
		to_string((ulong)geometry.surface_ibm_dropped_external_support));
	for(const std::string& w : geometry.surface_ibm_geometry_report.warnings) print_kv_row("IBM warning", w);

	constexpr std::uint64_t bytes_per_marker = 17ull * sizeof(float);
	const std::uint64_t count = (std::uint64_t)geometry.surface_ibm_markers.size();
	if(count > std::numeric_limits<std::uint64_t>::max() / bytes_per_marker) abort_case("| ERROR: SurfaceIBM marker-buffer size overflow. |");
	const std::uint64_t bytes = count * bytes_per_marker;
	const std::uint64_t mb = bytes / 1048576ull + (bytes % 1048576ull != 0ull ? 1ull : 0ull);
	const std::uint64_t peak = saturated_add_mb(geometry.uniform_core_mb, mb);
	print_kv_row("IBM GPU budget", "<= " + to_string((ulong)mb) + " MB marker buffers/device, runtime peak <= " + to_string((ulong)peak) + " MB/device");
	if(peak > (std::uint64_t)domain.gpu_memory_estimate.total_per_device_mb) {
		domain.gpu_memory_estimate.total_per_device_mb = (uint)std::min<std::uint64_t>(peak, std::numeric_limits<uint>::max());
		domain.gpu_memory_estimate.extra_per_device_mb = peak >= domain.gpu_memory_estimate.core_per_device_mb
			? (uint)std::min<std::uint64_t>(peak - domain.gpu_memory_estimate.core_per_device_mb, std::numeric_limits<uint>::max()) : 0u;
		const std::uint64_t doms = (std::uint64_t)deck.Dx * deck.Dy * deck.Dz;
		const std::uint64_t pmb = (doms != 0u && peak > std::numeric_limits<std::uint64_t>::max() / doms) ? std::numeric_limits<std::uint64_t>::max() : peak * doms;
		domain.gpu_memory_estimate.total_project_mb = (uint)std::min<std::uint64_t>(pmb, std::numeric_limits<uint>::max());
	}
	if(deck.gpu_memory_mesh_control_requested && peak > (std::uint64_t)usable_gpu_memory_request_mb(deck.memory)) {
		abort_case("| ERROR: SurfaceIBM runtime buffers exceed the requested per-device budget. |");
	}
}

void print_geometry_summary(const CaseContext& ctx) {
	const CaseGeometry& geometry = ctx.geometry;
	print_kv_row("Geometry STL", geometry.stl_path);
	print_kv_row("STL bounds SI", "x=[" + to_string(geometry.stl_min_si.x, 3u) + ", " + to_string(geometry.stl_max_si.x, 3u) +
		"], y=[" + to_string(geometry.stl_min_si.y, 3u) + ", " + to_string(geometry.stl_max_si.y, 3u) +
		"], z=[" + to_string(geometry.stl_min_si.z, 3u) + ", " + to_string(geometry.stl_max_si.z, 3u) + "]");
	print_kv_row("Geometry", "scaled by " + to_string(geometry.scale_geom, 4u) + ", ready for voxelization");
}

} // namespace luw::cases
