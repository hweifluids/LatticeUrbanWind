#pragma once

#include "../utilities.hpp"
#include "surface_ibm_geometry.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace luw::cases {

struct CaseContext;

std::filesystem::path select_culbm_geometry_candidate(
	const std::filesystem::path& project_directory,
	const std::string& case_name,
	bool profile_generation);

struct CaseGeometry {
	std::string stl_path;
	std::unique_ptr<Mesh> mesh;
	std::uint64_t voxelization_transient_mb = 0u;
	std::uint64_t uniform_core_mb = 0u;
	std::uint64_t uniform_voxel_peak_mb = 0u;
	std::uint64_t nested_voxel_peak_mb = 0u;
	std::uint64_t exact_mesh_peak_mb = 0u;
	float3 stl_size_si = float3(0.0f);
	float3 stl_min_si = float3(0.0f);
	float3 stl_max_si = float3(0.0f);
	float3 domain_min_si = float3(0.0f);
	float target_lbm_x = 0.0f;
	float scale_geom = 1.0f;

	std::vector<luw::surface_ibm::Marker> surface_ibm_markers;
	luw::surface_ibm::GeometryReport surface_ibm_geometry_report;
	std::size_t surface_ibm_dropped_external_support = 0u;
	double surface_ibm_active_marker_area_lu2 = 0.0;
};

void load_case_geometry(CaseContext& ctx);
void build_surface_ibm_markers(CaseContext& ctx);
void print_geometry_summary(const CaseContext& ctx);

} // namespace luw::cases
