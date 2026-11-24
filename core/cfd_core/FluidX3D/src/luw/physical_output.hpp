#pragma once

#include <cstdint>
#include <functional>
#include <string>

#ifndef FLUIDX3D_HAS_VTKHDF
#define FLUIDX3D_HAS_VTKHDF 0
#endif

namespace luw {

struct PhysicalGridView {
	std::uint32_t nx = 0u;
	std::uint32_t ny = 0u;
	std::uint32_t nz = 0u;
	std::uint32_t z_begin = 0u;
	std::uint32_t z_count = 0u;
	double origin_x = 0.0;
	double origin_y = 0.0;
	double origin_z = 0.0;
	double spacing_x = 0.0;
	double spacing_y = 0.0;
	double spacing_z = 0.0;

	std::function<float(std::uint64_t, std::uint32_t)> velocity_at;
	std::function<float(std::uint64_t)> density_at;
	std::function<float(std::uint64_t)> temperature_at;
	std::function<std::uint8_t(std::uint64_t)> flags_at;

	const float* velocity_x = nullptr;
	const float* velocity_y = nullptr;
	const float* velocity_z = nullptr;
	const float* velocity_xyz = nullptr;
	const float* density = nullptr;
	const float* temperature = nullptr;
	const std::uint8_t* flags = nullptr;

	double velocity_scale = 1.0;
	double density_scale = 1.0;
	double temperature_scale = 1.0;
	double temperature_offset = 0.0;

	std::uint32_t output_nz() const noexcept;
	std::uint64_t source_point_count() const noexcept;
	std::uint64_t output_point_count() const noexcept;
	bool valid(std::string* error = nullptr) const;
};

struct PhysicalAglSurfaceView {
	const float* ground_z = nullptr;
	std::uint64_t ground_count = 0ull;
};

bool count_agl_points(const PhysicalGridView& grid,
                      const PhysicalAglSurfaceView& surface,
                      std::uint64_t& point_count,
                      std::string& error);

bool write_global_structured_vtk(const std::string& path,
                                 const PhysicalGridView& grid,
                                 std::string& error);
bool write_global_structured_netcdf(const std::string& path,
                                    const PhysicalGridView& grid,
                                    std::string& error);
bool write_global_structured_vtkhdf(const std::string& path,
                                    const PhysicalGridView& grid,
                                    std::string& error);

bool write_agl_points_vtk(const std::string& path,
                          const PhysicalGridView& grid,
                          const PhysicalAglSurfaceView& surface,
                          std::string& error);
bool write_agl_points_netcdf(const std::string& path,
                             const PhysicalGridView& grid,
                             const PhysicalAglSurfaceView& surface,
                             std::string& error);

} // namespace luw
