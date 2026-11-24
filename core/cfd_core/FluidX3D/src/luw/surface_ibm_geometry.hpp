#pragma once

#include "surface_ibm_config.hpp"
#include "../utilities.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace luw::surface_ibm {

struct Marker {
	float3 position_lu{};
	float3 wall_velocity_lu{};
	float3 normal{};
	float area_lu2 = 0.0f;
	std::uint32_t body_id = 0;
	std::uint32_t source_triangle = 0;
	std::uint64_t global_id = 0;
};

struct GeometryReport {
	std::size_t input_triangles = 0;
	std::size_t valid_triangles = 0;
	std::size_t degenerate_triangles = 0;
	std::size_t duplicate_triangles = 0;
	std::size_t coincident_union_pairs = 0;
	std::size_t internal_triangles = 0;
	std::size_t ambiguous_triangles = 0;
	std::size_t retained_triangles = 0;
	std::size_t internal_patches = 0;
	std::size_t ambiguous_patches = 0;
	std::size_t connected_components = 0;
	std::size_t watertight_components = 0;
	std::size_t open_edges = 0;
	std::size_t nonmanifold_edges = 0;
	std::size_t markers = 0;
	double input_area_lu2 = 0.0;
	double valid_area_lu2 = 0.0;
	double retained_area_lu2 = 0.0;
	double marker_area_lu2 = 0.0;
	std::vector<std::string> warnings;
};

struct GeometrySlab {
	double lower_z_lu = 0.0;
	double upper_z_lu = 0.0;
	bool include_lower_plane = true;
};

bool build_surface_ibm_geometry(const Mesh& mesh,
                                const Config& config,
                                std::vector<Marker>& markers,
                                GeometryReport& report,
                                std::string& error,
                                const GeometrySlab* slab = nullptr);

} // namespace luw::surface_ibm
