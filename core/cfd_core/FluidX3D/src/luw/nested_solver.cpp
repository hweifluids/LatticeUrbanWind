#include "nested_solver.hpp"
#include "nested_interface.hpp"
#include "surface_ibm.hpp"
#include "surface_ibm_geometry.hpp"
#include "../lbm.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace luw {
namespace {

using std::uint32_t;
using std::uint64_t;

uint64_t index_3d(const uint32_t x, const uint32_t y, const uint32_t z, const uint32_t nx, const uint32_t ny) {
	return (uint64_t)x + ((uint64_t)y + (uint64_t)z * ny) * nx;
}

bool checked_product(const uint64_t a, const uint64_t b, uint64_t& result) {
	if (a != 0u && b > std::numeric_limits<uint64_t>::max() / a) return false;
	result = a * b;
	return true;
}

bool checked_u32_product(const uint32_t a, const uint32_t b, uint32_t& result) {
	const uint64_t product = (uint64_t)a * b;
	if (product > std::numeric_limits<uint32_t>::max()) return false;
	result = (uint32_t)product;
	return true;
}

bool nested_device_capacity_available(const uint64_t required_per_device_mb,
                                      const uint32_t dx, const uint32_t dy, const uint32_t dz,
                                      std::string& error) {
	const uint64_t count64 = (uint64_t)dx * dy * dz;
	if (count64 == 0u || count64 > std::numeric_limits<uint32_t>::max()) {
		error = "nested LBM VRAM preflight received an invalid domain count";
		return false;
	}
	const vector<Device_Info> devices = smart_device_selection((uint)count64, true);
	uint64_t available_mb = std::numeric_limits<uint64_t>::max();
	for (const Device_Info& d : devices) available_mb = std::min(available_mb, (uint64_t)d.memory);
	constexpr uint64_t safety_reserve_mb = 512u;
	const uint64_t usable_mb = available_mb > safety_reserve_mb ? available_mb - safety_reserve_mb : available_mb * 9u / 10u;
	if (required_per_device_mb > usable_mb) {
		error = "nested hierarchy needs " + std::to_string(required_per_device_mb) +
		        " MB per selected GPU, but only " + std::to_string(available_mb) + " MB is installed";
		return false;
	}
	return true;
}

uint32_t round_up_multiple(const uint32_t value, const uint32_t multiple, bool& ok) {
	ok = multiple > 0u;
	if (!ok) return 0u;
	const uint64_t rounded = ((uint64_t)value + multiple - 1u) / multiple * multiple;
	ok = rounded <= std::numeric_limits<uint32_t>::max();
	return ok ? (uint32_t)rounded : 0u;
}

float fine_horizontal_coordinate_from_coarse(const float c, const uint32_t ratio) {
	return (c + 0.5f) * (float)ratio - 0.5f;
}

float fine_vertical_coordinate_from_coarse(const float c, const uint32_t ratio) {
	return (c - 0.5f) * (float)ratio + 0.5f;
}

float3 fine_coordinate_from_coarse(const float3& c, const uint32_t ratio) {
	return float3(fine_horizontal_coordinate_from_coarse(c.x, ratio),
	              fine_horizontal_coordinate_from_coarse(c.y, ratio),
	              fine_vertical_coordinate_from_coarse(c.z, ratio));
}

std::unique_ptr<Mesh> make_common_finest_mesh(const Mesh& source, const uint32_t ratio) {
	auto result = std::make_unique<Mesh>(source.triangle_number, fine_coordinate_from_coarse(source.center, ratio));
	for (uint32_t t = 0u; t < source.triangle_number; ++t) {
		result->p0[t] = fine_coordinate_from_coarse(source.p0[t], ratio);
		result->p1[t] = fine_coordinate_from_coarse(source.p1[t], ratio);
		result->p2[t] = fine_coordinate_from_coarse(source.p2[t], ratio);
	}
	result->find_bounds();
	return result;
}

struct CommonFinestRasterLayout {
	uint32_t ratio = 1u;
	uint32_t nx = 0u, ny = 0u, nz = 0u;
	float stl_top_coarse_lbm_z = 0.0f;
	float terrain_top_common_finest_z = -std::numeric_limits<float>::max();
	std::unique_ptr<Mesh> mesh;
};

bool make_nested_surface_markers(const Mesh& source, const VerticalNestingLevelPlan& level,
                                 const surface_ibm::Config& config, std::vector<surface_ibm::Marker>& markers,
                                 std::string& error) {
	const float ratio = (float)level.ratio_to_coarse;
	const auto transform = [&](const float3& p) {
		return float3((p.x + 0.5f) * ratio - 0.5f,
		              (p.y + 0.5f) * ratio - 0.5f,
		              (p.z - 0.5f) * ratio + (float)level.physical_first_z() - 0.5f - (float)(level.z_begin_agl_si / level.dx_si));
	};
	Mesh mesh(source.triangle_number, transform(source.center));
	for (uint32_t t = 0u; t < source.triangle_number; ++t) {
		mesh.p0[t] = transform(source.p0[t]);
		mesh.p1[t] = transform(source.p1[t]);
		mesh.p2[t] = transform(source.p2[t]);
	}
	mesh.find_bounds();
	surface_ibm::GeometrySlab slab;
	slab.lower_z_lu = (double)level.physical_first_z() - 0.5;
	slab.upper_z_lu = (double)level.physical_end_z() - 0.5;
	slab.include_lower_plane = level.z_begin_agl_si > 0.0;
	surface_ibm::GeometryReport report;
	if (!surface_ibm::build_surface_ibm_geometry(mesh, config, markers, report, error, &slab)) return false;
	const auto fits = [](const float p, const uint32_t n) {
		const int c = (int)std::floor((double)p + 0.5);
		return c >= 2 && c <= (int)n - 3;
	};
	markers.erase(std::remove_if(markers.begin(), markers.end(),
		[&](const surface_ibm::Marker& m) {
			const float3 s = m.position_lu + config.retraction_lu * m.normal;
			return !fits(m.position_lu.x, level.nx) || !fits(m.position_lu.y, level.ny) ||
			       !fits(s.x, level.nx) || !fits(s.y, level.ny);
		}), markers.end());
	return true;
}

bool make_common_finest_raster_layout(const VerticalNestingPlan& plan, const Mesh& transformed_mesh,
                                      const uint32_t dx, const uint32_t dy, const uint32_t dz,
                                      const NestedCommonFinestTerrain* terrain,
                                      CommonFinestRasterLayout& layout, std::string& error) {
	layout = CommonFinestRasterLayout{};
	if (plan.levels.empty() || transformed_mesh.triangle_number == 0u) {
		error = "nested geometry needs a non-empty STL mesh and at least one planned slab";
		return false;
	}
	const uint32_t finest_ratio = plan.levels.front().ratio_to_coarse;
	if (finest_ratio != 2u && finest_ratio != 4u) {
		error = "nested geometry supports only a 2x or 4x finest refinement ratio";
		return false;
	}
	if (!checked_u32_product(plan.levels.back().nx, finest_ratio, layout.nx) ||
	    !checked_u32_product(plan.levels.back().ny, finest_ratio, layout.ny)) {
		error = "common-finest geometry dimensions overflow uint32";
		return false;
	}
	if (terrain && (terrain->nx != layout.nx || terrain->ny != layout.ny || !terrain->valid())) {
		error = "common-finest terrain dimensions do not match nested finest grid";
		return false;
	}
	layout.ratio = finest_ratio;
	layout.stl_top_coarse_lbm_z = transformed_mesh.pmax.z;
	layout.mesh = make_common_finest_mesh(transformed_mesh, finest_ratio);
	const float mesh_top = layout.mesh->pmax.z;
	if (!std::isfinite(mesh_top)) { error = "STL highest z is non-finite"; return false; }
	layout.terrain_top_common_finest_z = terrain ? terrain->highest_solid_z() : -std::numeric_limits<float>::max();
	const float top = std::max(mesh_top, layout.terrain_top_common_finest_z);
	const double rows_real = std::max(1.0, std::ceil((double)top + 0.5));
	const double finest_dx_si = plan.coarse_dx_si / (double)finest_ratio;
	const double active_rows_real = 1.0 + plan.domain_height_agl_si / finest_dx_si;
	if (!vertical_nesting_nearly_integer(active_rows_real) || active_rows_real <= 0.0 ||
	    active_rows_real > (double)std::numeric_limits<uint32_t>::max() ||
	    rows_real > (double)std::numeric_limits<uint32_t>::max()) {
		error = "STL highest z cannot be represented by common-finest raster";
		return false;
	}
	const uint32_t requested_rows = std::min((uint32_t)rows_real, (uint32_t)std::llround(active_rows_real));
	bool rounded_ok = false;
	layout.nz = round_up_multiple(requested_rows, dz, rounded_ok);
	if (!rounded_ok || layout.nz == 0u) { error = "common-finest geometry Nz cannot be padded for Dz"; return false; }
	if (dx == 0u || dy == 0u || layout.nx % dx != 0u || layout.ny % dy != 0u) {
		error = "common-finest geometry dimensions are not divisible by Dx/Dy";
		return false;
	}
	return true;
}

uint32_t nearest_seed_xy(const uint32_t idx, const uint32_t ratio, const uint32_t coarse_extent) {
	return coarse_extent == 0u ? 0u : std::min(coarse_extent - 1u, idx / ratio);
}

uint32_t nearest_seed_z_for_height(const double h_agl, const double coarse_dx, const uint32_t coarse_nz) {
	if (coarse_nz == 0u) return 0u;
	const long long r = std::llround(h_agl / coarse_dx + 0.5);
	if (r <= 0ll) return 0u;
	return (uint64_t)r >= coarse_nz ? coarse_nz - 1u : (uint32_t)r;
}

void set_solid_flag(unsigned char& flag) { flag = (unsigned char)((flag & ~TYPE_E) | TYPE_S); }
void set_fluid_flag(unsigned char& flag) { flag = (unsigned char)(flag & ~TYPE_S); }

bool make_common_finest_masks(const VerticalNestingPlan& plan, const CommonFinestRasterLayout& layout,
                              const uint32_t dx, const uint32_t dy, const uint32_t dz,
                              const NestedLbmPhysics& physics, std::vector<std::vector<unsigned char>>& masks,
                              NestedGeometrySummary& summary, std::string& error,
                              const NestedCommonFinestTerrain* terrain, const float compact_base_top_coarse_lbm) {
	const uint32_t finest_ratio = layout.ratio;
	const uint32_t raster_nx = layout.nx, raster_ny = layout.ny, raster_nz = layout.nz;
	const double finest_dx_si = plan.coarse_dx_si / (double)finest_ratio;
	const float fine_nu = physics.coarse_nu * (float)finest_ratio;
	const float fine_alpha = physics.coarse_alpha * (float)finest_ratio;
	if (!(std::isfinite(fine_nu) && fine_nu > 0.0f && std::isfinite(fine_alpha) && fine_alpha >= 0.0f)) {
		error = "common-finest geometry received invalid transport coefficients";
		return false;
	}

	LBM raster(raster_nx, raster_ny, raster_nz, dx, dy, dz, fine_nu, 0.0f, 0.0f, 0.0f, 0.0f, fine_alpha, physics.beta);
	raster.voxelize_mesh_on_device(layout.mesh.get(), TYPE_S);
	raster.flags.read_from_device();

	const bool remove_compact_base = std::isfinite(compact_base_top_coarse_lbm);
	const float compact_base_top_cf = remove_compact_base
		? fine_vertical_coordinate_from_coarse(compact_base_top_coarse_lbm, finest_ratio)
		: std::numeric_limits<float>::quiet_NaN();
	uint64_t compact_base_removed = 0u;
	if (remove_compact_base) {
		for (uint32_t z = 0u; z < raster_nz; ++z) {
			if ((float)z >= compact_base_top_cf) continue;
			for (uint32_t y = 0u; y < raster_ny; ++y) {
				for (uint32_t x = 0u; x < raster_nx; ++x) {
					const uint64_t n = index_3d(x, y, z, raster_nx, raster_ny);
					if ((raster.flags[(ulong)n] & TYPE_S) == 0u) continue;
					raster.flags[(ulong)n] = (uchar)(raster.flags[(ulong)n] & ~TYPE_S);
					++compact_base_removed;
				}
			}
		}
	}

	uint64_t terrain_solid = 0u;
	if (terrain) {
		for (uint32_t z = 0u; z < raster_nz; ++z) {
			for (uint32_t y = 0u; y < raster_ny; ++y) {
				for (uint32_t x = 0u; x < raster_nx; ++x) {
					const uint64_t col = index_3d(x, y, 0u, raster_nx, raster_ny);
					const uint64_t n = index_3d(x, y, z, raster_nx, raster_ny);
					if ((float)z < terrain->solid_below_z[(std::size_t)col]) {
						if ((raster.flags[(ulong)n] & TYPE_S) == 0u) ++terrain_solid;
						raster.flags[(ulong)n] = (uchar)((raster.flags[(ulong)n] & ~TYPE_E) | TYPE_S);
					}
				}
			}
		}
	}

	uint64_t finest_solid = 0u;
	for (ulong n = 0ull; n < raster.get_N(); ++n) if ((raster.flags[n] & TYPE_S) != 0u) ++finest_solid;

	masks.clear();
	masks.resize(plan.levels.size());
	summary.solid_cells_per_plan_level.assign(plan.levels.size(), 0u);
	for (std::size_t li = 0u; li < plan.levels.size(); ++li) {
		const VerticalNestingLevelPlan& level = plan.levels[li];
		const uint32_t q = finest_ratio / level.ratio_to_coarse;
		uint64_t cell_count = 0u, xy_count = 0u;
		if (!checked_product(level.nx, level.ny, xy_count) ||
		    !checked_product(xy_count, level.physical_nz, cell_count) ||
		    cell_count > (uint64_t)std::numeric_limits<std::size_t>::max()) {
			error = "nested geometry target mask size overflows memory";
			return false;
		}
		masks[li].assign((std::size_t)cell_count, 0u);
		const double begin_fine_real = level.z_begin_agl_si / finest_dx_si;
		if (!vertical_nesting_nearly_integer(begin_fine_real)) {
			error = "nested geometry interface not aligned to common-finest logical z";
			return false;
		}
		const uint64_t first_physical_fine_z = 1u + (uint64_t)std::llround(begin_fine_real);
		const uint64_t votes_per_cell = (uint64_t)q * q * q;

		std::vector<uint64_t> z_solid(level.physical_nz, 0u);
		parallel_for((ulong)level.physical_nz, [&](const ulong z_idx) {
			const uint32_t z = (uint32_t)z_idx;
			uint64_t row_solid = 0u;
			for (uint32_t y = 0u; y < level.ny; ++y) {
				for (uint32_t x = 0u; x < level.nx; ++x) {
					uint64_t solid_votes = 0u;
					for (uint32_t qz = 0u; qz < q; ++qz) {
						const uint64_t fz = first_physical_fine_z + (uint64_t)z * q + qz;
						if (fz >= raster_nz) continue;
						for (uint32_t qy = 0u; qy < q; ++qy) {
							const uint32_t fy = y * q + qy;
							for (uint32_t qx = 0u; qx < q; ++qx) {
								const uint32_t fx = x * q + qx;
								const uint64_t fi = index_3d(fx, fy, (uint32_t)fz, raster_nx, raster_ny);
								if ((raster.flags[(ulong)fi] & TYPE_S) != 0u) ++solid_votes;
							}
						}
					}
					if (nested_cell_is_solid_from_finest_count(solid_votes, votes_per_cell)) {
						masks[li][(std::size_t)index_3d(x, y, z, level.nx, level.ny)] = 1u;
						++row_solid;
					}
				}
			}
			z_solid[z] = row_solid;
		});
		for (const uint64_t rs : z_solid) summary.solid_cells_per_plan_level[li] += rs;
	}

	summary.common_finest_ratio = finest_ratio;
	summary.raster_nx = raster_nx; summary.raster_ny = raster_ny; summary.raster_nz = raster_nz;
	summary.stl_top_coarse_lbm_z = layout.stl_top_coarse_lbm_z;
	summary.terrain_top_common_finest_z = layout.terrain_top_common_finest_z;
	summary.compact_base_top_common_finest_z = compact_base_top_cf;
	summary.common_finest_solid_cells = finest_solid;
	summary.terrain_solid_cells = terrain_solid;
	summary.compact_base_solid_cells_removed = compact_base_removed;
	return true;
}

struct SeedEquilibriumFaces { bool west = false, east = false, south = false, north = false; };
struct SeedSolidTemperatureColumns { std::vector<unsigned char> prescribed; std::vector<float> temperature; };

SeedEquilibriumFaces inspect_seed_equilibrium_faces(const NestedSeedState& seed) {
	SeedEquilibriumFaces r;
	if (!seed.valid()) return r;
	auto is_eq = [&](const uint32_t x, const uint32_t y, const uint32_t z) {
		return (seed.flags[(std::size_t)index_3d(x, y, z, seed.nx, seed.ny)] & TYPE_E) != 0u;
	};
	for (uint32_t z = 0u; z < seed.nz; ++z) {
		for (uint32_t y = 0u; y < seed.ny; ++y) {
			if (!r.west && is_eq(0u, y, z)) r.west = true;
			if (!r.east && is_eq(seed.nx - 1u, y, z)) r.east = true;
		}
		for (uint32_t x = 0u; x < seed.nx; ++x) {
			if (!r.south && is_eq(x, 0u, z)) r.south = true;
			if (!r.north && is_eq(x, seed.ny - 1u, z)) r.north = true;
		}
	}
	return r;
}

SeedSolidTemperatureColumns inspect_seed_solid_temperature_columns(const NestedSeedState& seed) {
	SeedSolidTemperatureColumns r;
	if (!seed.valid() || seed.temperature.empty()) return r;
	const std::size_t cols = (std::size_t)seed.nx * (std::size_t)seed.ny;
	r.prescribed.assign(cols, 0u);
	r.temperature.assign(cols, 1.0f);
	for (uint32_t y = 0u; y < seed.ny; ++y) {
		for (uint32_t x = 0u; x < seed.nx; ++x) {
			const std::size_t col = (std::size_t)x + (std::size_t)y * (std::size_t)seed.nx;
			for (uint32_t z = 0u; z < seed.nz; ++z) {
				const std::size_t n = (std::size_t)index_3d(x, y, z, seed.nx, seed.ny);
				if ((seed.flags[n] & (TYPE_S | TYPE_T)) != (TYPE_S | TYPE_T) || !std::isfinite(seed.temperature[n])) continue;
				r.prescribed[col] = 1u;
				r.temperature[col] = seed.temperature[n];
				break;
			}
		}
	}
	return r;
}

void copy_seed_cell(const NestedSeedState& seed, const uint64_t src, LBM& target, const uint64_t dst) {
	target.rho[(ulong)dst] = seed.rho[(std::size_t)src];
	target.u.x[(ulong)dst] = seed.ux[(std::size_t)src];
	target.u.y[(ulong)dst] = seed.uy[(std::size_t)src];
	target.u.z[(ulong)dst] = seed.uz[(std::size_t)src];
	if (target.has_temperature()) target.T[(ulong)dst] = seed.temperature.empty() ? 1.0f : seed.temperature[(std::size_t)src];
	target.flags[(ulong)dst] = seed.flags[(std::size_t)src];
}

void populate_level_from_seed(const NestedSeedState& seed, const VerticalNestingPlan& complete_plan,
                              const VerticalNestingLevelPlan& level_plan, const std::vector<unsigned char>& physical_mask,
                              const SeedEquilibriumFaces& eq_faces, const SeedSolidTemperatureColumns& solid_T,
                              const bool is_finest_ground, const bool is_coarsest_sky, LBM& target) {
	const uint32_t ratio = level_plan.ratio_to_coarse;
	const uint32_t nx = target.get_Nx(), ny = target.get_Ny(), nz = target.get_Nz();
	for (uint32_t z = 0u; z < nz; ++z) {
		const bool physical = z >= level_plan.physical_first_z() && z < level_plan.physical_end_z();
		const uint32_t pz = physical ? z - level_plan.physical_first_z() : 0u;
		uint32_t sz = 0u;
		if (physical) {
			const double h = level_plan.z_begin_agl_si + ((double)pz + 0.5) * level_plan.dx_si;
			sz = nearest_seed_z_for_height(h, complete_plan.coarse_dx_si, seed.nz);
		} else if (z == level_plan.upper_ghost_z() && is_coarsest_sky) sz = seed.nz - 1u;
		else if (z == level_plan.lower_ghost_z() && is_finest_ground) sz = 0u;
		else sz = std::min(seed.nz - 1u, 1u);

		for (uint32_t y = 0u; y < ny; ++y) {
			const uint32_t sy = nearest_seed_xy(y, ratio, seed.ny);
			for (uint32_t x = 0u; x < nx; ++x) {
				const uint32_t sx = nearest_seed_xy(x, ratio, seed.nx);
				const uint64_t src = index_3d(sx, sy, sz, seed.nx, seed.ny);
				const uint64_t dst = index_3d(x, y, z, nx, ny);
				copy_seed_cell(seed, src, target, dst);

				if (physical) {
					unsigned char& flag = target.flags[(ulong)dst];
					if (physical_mask[(std::size_t)index_3d(x, y, pz, nx, ny)] != 0u) {
						flag = (uchar)(flag & ~TYPE_T);
						const std::size_t col = (std::size_t)sx + (std::size_t)sy * (std::size_t)seed.nx;
						const uchar sf = seed.flags[(std::size_t)src];
						const bool src_prescribed = (sf & (TYPE_S | TYPE_T)) == (TYPE_S | TYPE_T) &&
							!seed.temperature.empty() && std::isfinite(seed.temperature[(std::size_t)src]);
						if (src_prescribed) {
							flag = (uchar)(flag | TYPE_T);
						} else if (target.has_temperature() && col < solid_T.prescribed.size() && solid_T.prescribed[col] != 0u) {
							target.T[(ulong)dst] = solid_T.temperature[col];
							flag = (uchar)(flag | TYPE_T);
						}
						set_solid_flag(flag);
						target.u.x[(ulong)dst] = 0.0f; target.u.y[(ulong)dst] = 0.0f; target.u.z[(ulong)dst] = 0.0f;
					} else {
						set_fluid_flag(flag);
						const uchar sf = seed.flags[(std::size_t)src];
						flag = (uchar)(flag & ~(TYPE_E | TYPE_T));
						if ((x == 0u && eq_faces.west) || (x + 1u == nx && eq_faces.east) ||
						    (y == 0u && eq_faces.south) || (y + 1u == ny && eq_faces.north)) {
							flag = (uchar)(flag | TYPE_E);
							if (target.has_temperature() && (sf & TYPE_S) == 0u && (sf & TYPE_T) != 0u &&
							    !seed.temperature.empty() && std::isfinite(seed.temperature[(std::size_t)src])) {
								flag = (uchar)(flag | TYPE_T);
							}
						}
					}
				} else if (is_internal_nested_ghost_row(z, level_plan.lower_ghost_z(), level_plan.upper_ghost_z(), is_finest_ground, is_coarsest_sky)) {
					set_solid_flag(target.flags[(ulong)dst]);
					target.u.x[(ulong)dst] = 0.0f; target.u.y[(ulong)dst] = 0.0f; target.u.z[(ulong)dst] = 0.0f;
				}
			}
		}
	}
	if (is_finest_ground) {
		for (uint32_t y = 0u; y < ny; ++y) {
			for (uint32_t x = 0u; x < nx; ++x) {
				const uint64_t n = index_3d(x, y, level_plan.lower_ghost_z(), nx, ny);
				set_solid_flag(target.flags[(ulong)n]);
				target.u.x[(ulong)n] = 0.0f; target.u.y[(ulong)n] = 0.0f; target.u.z[(ulong)n] = 0.0f;
			}
		}
	}
}

} // namespace

uint64_t NestedSeedState::cell_count() const noexcept { return (uint64_t)nx * ny * nz; }
bool NestedSeedState::valid() const noexcept {
	const uint64_t c = cell_count();
	return nx > 0u && ny > 0u && nz > 0u && rho.size() == c && ux.size() == c && uy.size() == c &&
	       uz.size() == c && flags.size() == c && (temperature.empty() || temperature.size() == c);
}
bool NestedCommonFinestTerrain::valid() const noexcept {
	const uint64_t c = (uint64_t)nx * ny;
	if (nx == 0u || ny == 0u || solid_below_z.size() != c) return false;
	for (const float z : solid_below_z) if (!std::isfinite(z)) return false;
	return true;
}
float NestedCommonFinestTerrain::highest_solid_z() const noexcept {
	return valid() ? *std::max_element(solid_below_z.begin(), solid_below_z.end()) : -std::numeric_limits<float>::max();
}

NestedSeedState capture_nested_seed_state(LBM& solver) {
	NestedSeedState r;
	r.nx = solver.get_Nx(); r.ny = solver.get_Ny(); r.nz = solver.get_Nz();
	const uint64_t count = r.cell_count();
	r.rho.resize((std::size_t)count); r.ux.resize((std::size_t)count);
	r.uy.resize((std::size_t)count); r.uz.resize((std::size_t)count);
	r.flags.resize((std::size_t)count);
	const bool has_temp = solver.has_temperature();
	if (has_temp) r.temperature.resize((std::size_t)count);
	parallel_for((ulong)count, [&](const ulong n) {
		r.rho[(std::size_t)n] = solver.rho[n];
		r.ux[(std::size_t)n] = solver.u.x[n];
		r.uy[(std::size_t)n] = solver.u.y[n];
		r.uz[(std::size_t)n] = solver.u.z[n];
		r.flags[(std::size_t)n] = solver.flags[n];
		if (has_temp) r.temperature[(std::size_t)n] = solver.T[n];
	});
	return r;
}

std::vector<NestedLbmLevel> NestedVerticalLbm::make_scheduler_levels() const {
	std::vector<NestedLbmLevel> r;
	r.reserve(levels.size());
	for (std::size_t i = 0u; i < levels.size(); ++i) {
		const NestedOwnedLbmLevel& owned = levels[i];
		const VerticalNestingLevelPlan& level = owned.plan;
		NestedLbmLevel sl;
		sl.solver = owned.solver.get();
		sl.refinement_to_parent = i == 0u ? 1u : 2u;
		sl.dt_si = coarse_dt_si / (double)level.ratio_to_coarse;
		sl.label = level.label;
		sl.lower_ghost_z = level.lower_ghost_z();
		sl.upper_ghost_z = level.upper_ghost_z();
		sl.physical_first_z = level.physical_first_z();
		sl.physical_end_z = level.physical_end_z();
		r.push_back(std::move(sl));
	}
	return r;
}

bool NestedVerticalLbm::valid() const noexcept {
	if (!plan.valid || !plan.enabled || levels.empty()) return false;
	for (const NestedOwnedLbmLevel& l : levels) {
		if (!l.solver || l.plan.allocated_nz != l.solver->get_Nz()) return false;
	}
	return true;
}

uint64_t NestedStitchedFields::cell_count() const noexcept { return (uint64_t)nx * ny * nz; }
bool NestedStitchedFields::valid() const noexcept {
	const uint64_t c = cell_count();
	return nx > 0u && ny > 0u && nz > 0u && dx_si > 0.0f &&
	       rho.size() == c && u.size() == 3u * c && flags.size() == c &&
	       (temperature.empty() || temperature.size() == c);
}

bool build_nested_vertical_lbm(const VerticalNestingPlan& plan, const NestedSeedState& seed,
                               const Mesh& transformed_mesh, const uint32_t dx, const uint32_t dy, const uint32_t dz,
                               const NestedLbmPhysics& physics, NestedVerticalLbm& out, std::string& error,
                               const NestedCommonFinestTerrain* terrain, const float compact_base_top_coarse_lbm) {
	out = NestedVerticalLbm{}; error.clear();
	if (!plan.enabled || !plan.valid || plan.levels.size() < 2u || plan.levels.size() > 3u) {
		error = "nested LBM build needs a valid enabled two- or three-level plan"; return false;
	}
	if (!seed.valid() || seed.nx != plan.levels.back().nx || seed.ny != plan.levels.back().ny) {
		error = "nested LBM seed dimensions mismatch"; return false;
	}
	if (dx == 0u || dy == 0u || dz == 0u) { error = "zero domain count"; return false; }
	if (!(std::isfinite(physics.coarse_dt_si) && physics.coarse_dt_si > 0.0) ||
	    !(std::isfinite(physics.coarse_nu) && physics.coarse_nu > 0.0f) ||
	    !(std::isfinite(physics.coarse_alpha) && physics.coarse_alpha >= 0.0f) ||
	    physics.temperature_outlet_face < 0 || physics.temperature_outlet_face > 4) {
		error = "nested LBM build received invalid coarse transport scaling"; return false;
	}
	if (physics.temperature_outlet_face != 0) {
		for (const VerticalNestingLevelPlan& level : plan.levels) {
			const bool x_norm = physics.temperature_outlet_face == (int)Temperature_Outlet_Face::West ||
			                    physics.temperature_outlet_face == (int)Temperature_Outlet_Face::East;
			if ((x_norm ? level.nx / dx : level.ny / dy) < 2u) {
				error = "nested LBM scalar outlet needs >= 2 physical cells per domain along normal";
				return false;
			}
		}
	}

	CommonFinestRasterLayout raster_layout;
	if (!make_common_finest_raster_layout(plan, transformed_mesh, dx, dy, dz, terrain, raster_layout, error)) return false;

	const uint64_t hierarchy_core_mb = nested_hierarchy_vram_required_mb_per_device(plan, dx, dy, dz);
	if (hierarchy_core_mb == std::numeric_limits<uint64_t>::max() ||
	    physics.additional_gpu_memory_per_device_mb > std::numeric_limits<uint64_t>::max() - hierarchy_core_mb) {
		error = "nested hierarchy VRAM estimate overflow"; return false;
	}
	const uint64_t hierarchy_total_mb = hierarchy_core_mb + physics.additional_gpu_memory_per_device_mb;
	const surface_ibm::Config original_ibm = surface_ibm::get_config();
	surface_ibm::Config raster_ibm = original_ibm; raster_ibm.enabled = false;
	const surface_ibm::ScopedConfig geometry_scope(raster_ibm);
	const uint64_t raster_core_mb = lattice_vram_mib(raster_layout.nx, raster_layout.ny, raster_layout.nz, dx, dy, dz);
	const uint64_t vox_mb = voxelization_transient_vram_mb_per_device(transformed_mesh.triangle_number);
	const uint64_t peak_mb = std::max(hierarchy_total_mb, raster_core_mb + vox_mb);
	if (!nested_device_capacity_available(peak_mb, dx, dy, dz, error)) return false;

	std::vector<std::vector<unsigned char>> physical_masks;
	NestedGeometrySummary geometry;
	if (!make_common_finest_masks(plan, raster_layout, dx, dy, dz, physics, physical_masks, geometry, error, terrain, compact_base_top_coarse_lbm)) {
		return false;
	}

	out.plan = plan; out.geometry = std::move(geometry); out.coarse_dt_si = physics.coarse_dt_si;
	out.levels.reserve(plan.levels.size());
	const SeedEquilibriumFaces eq_faces = inspect_seed_equilibrium_faces(seed);
	const SeedSolidTemperatureColumns solid_T = inspect_seed_solid_temperature_columns(seed);

	const bool saved_buf_active = buffer_nudging_active;
	const int saved_buf_cells = buffer_n_cells;
	const float saved_buf_rate = buffer_inv_tau_lbmu;
	const bool saved_sponge_active = top_sponge_active;
	struct RestoreLayers {
		bool ba; int bc; float br; bool sa;
		~RestoreLayers() { buffer_nudging_active = ba; buffer_n_cells = bc; buffer_inv_tau_lbmu = br; top_sponge_active = sa; }
	} restore{saved_buf_active, saved_buf_cells, saved_buf_rate, saved_sponge_active};

	uint64_t total_markers = 0u;
	for (std::size_t rev = plan.levels.size(); rev > 0u; --rev) {
		const std::size_t plan_idx = rev - 1u;
		const VerticalNestingLevelPlan& lp = plan.levels[plan_idx];
		const float ratio = (float)lp.ratio_to_coarse;
		buffer_nudging_active = saved_buf_active;
		buffer_n_cells = std::max(1, saved_buf_cells * (int)lp.ratio_to_coarse);
		buffer_inv_tau_lbmu = saved_buf_rate / ratio;
		const bool is_sky = (plan_idx + 1u == plan.levels.size());
		top_sponge_active = saved_sponge_active && is_sky;

		std::vector<surface_ibm::Marker> markers;
		auto level_ibm = original_ibm;
		if (level_ibm.enabled) {
			level_ibm.support_z_min = (int)lp.physical_first_z();
			level_ibm.support_z_max = (int)lp.physical_end_z() - 1;
			if (!make_nested_surface_markers(transformed_mesh, lp, level_ibm, markers, error)) { out = NestedVerticalLbm{}; return false; }
			level_ibm.enabled = !markers.empty();
			if (markers.size() > original_ibm.max_markers - total_markers) {
				error = "nested SurfaceIBM exceeds marker budget across all slabs"; out = NestedVerticalLbm{}; return false;
			}
			total_markers += markers.size();
		}
		const surface_ibm::ScopedConfig level_scope(level_ibm);
		const bool is_ground = (plan_idx == 0u);
		const Wall_Model_Level_Scope wm_scope(ratio, is_ground);

		auto level_solver = std::make_unique<LBM>(
			lp.nx, lp.ny, lp.allocated_nz, dx, dy, dz,
			physics.coarse_nu * ratio, 0.0f, 0.0f, 0.0f, 0.0f,
			physics.coarse_alpha * ratio, physics.beta);
		if (level_solver->has_temperature()) {
			level_solver->set_gravity(physics.coarse_buoyancy_gx / ratio, physics.coarse_buoyancy_gy / ratio, physics.coarse_buoyancy_gz / ratio);
			level_solver->set_temperature_outlet_face(physics.temperature_outlet_face);
		}
		level_solver->set_rotation(physics.coarse_omega_x / ratio, physics.coarse_omega_y / ratio, physics.coarse_omega_z / ratio);
		populate_level_from_seed(seed, plan, lp, physical_masks[plan_idx], eq_faces, solid_T, is_ground, is_sky, *level_solver);
		if (level_ibm.enabled) {
			try {
				surface_ibm::attach(*level_solver, markers);
			} catch (const std::exception& ex) {
				error = "nested " + lp.label + " SurfaceIBM: " + ex.what();
				out = NestedVerticalLbm{};
				return false;
			}
		}

		NestedOwnedLbmLevel owned;
		owned.plan = lp;
		owned.plan_level_index = (uint32_t)plan_idx;
		for (const auto& m : markers) owned.surface_ibm_area_si += m.area_lu2 * lp.dx_si * lp.dx_si;
		owned.solver = std::move(level_solver);
		out.levels.push_back(std::move(owned));
	}
	if (original_ibm.enabled && total_markers == 0u) {
		error = "nested SurfaceIBM has no eligible immersed surfaces above compact ground";
		out = NestedVerticalLbm{};
		return false;
	}
	return out.valid();
}

bool stitch_nested_physical_fields(NestedVerticalLbm& nested, NestedStitchedFields& out, std::string& error) {
	out = NestedStitchedFields{}; error.clear();
	if (!nested.valid()) { error = "cannot stitch invalid nested LBM hierarchy"; return false; }
	const uint32_t finest_ratio = nested.geometry.common_finest_ratio;
	if (finest_ratio != 2u && finest_ratio != 4u) { error = "unsupported finest refinement ratio"; return false; }
	uint32_t out_nx = 0u, out_ny = 0u;
	if (!checked_u32_product(nested.plan.levels.back().nx, finest_ratio, out_nx) ||
	    !checked_u32_product(nested.plan.levels.back().ny, finest_ratio, out_ny)) {
		error = "nested stitched output horizontal overflow"; return false;
	}
	uint64_t out_nz64 = 0u;
	for (const VerticalNestingLevelPlan& level : nested.plan.levels) {
		const uint32_t q = finest_ratio / level.ratio_to_coarse;
		out_nz64 += (uint64_t)level.physical_nz * q;
	}
	uint64_t cell_count = 0u, xy_count = 0u;
	if (!checked_product(out_nx, out_ny, xy_count) || !checked_product(xy_count, out_nz64, cell_count)) {
		error = "nested stitched output exceeds memory"; return false;
	}

	out.nx = out_nx; out.ny = out_ny; out.nz = (uint32_t)out_nz64;
	out.dx_si = (float)(nested.plan.coarse_dx_si / finest_ratio);
	out.origin_z_above_ground_si = 0.5f * out.dx_si;
	const bool has_temp = nested.levels.front().solver->has_temperature();
	out.rho.assign((std::size_t)cell_count, 1.0f);
	out.u.assign((std::size_t)(3u * cell_count), 0.0f);
	out.flags.assign((std::size_t)cell_count, TYPE_S);
	if (has_temp) out.temperature.assign((std::size_t)cell_count, 1.0f);

	for (NestedOwnedLbmLevel& owned : nested.levels) {
		LBM& source = *owned.solver;
		const VerticalNestingLevelPlan& level = owned.plan;
		const uint32_t q = finest_ratio / level.ratio_to_coarse;
		source.rho.read_from_device();
		source.u.read_from_device();
		source.flags.read_from_device();
		if (has_temp) source.T.read_from_device();
		const uint64_t begin_fine = (uint64_t)std::llround(level.z_begin_agl_si / out.dx_si);
		const uint32_t src_nx = source.get_Nx(), src_ny = source.get_Ny();
		parallel_for((ulong)level.physical_nz, [&](const ulong z_idx) {
			const uint32_t z = (uint32_t)z_idx;
			const uint32_t source_z = level.physical_first_z() + z;
			for (uint32_t y = 0u; y < level.ny; ++y) {
				for (uint32_t x = 0u; x < level.nx; ++x) {
					const ulong si = (ulong)index_3d(x, y, source_z, src_nx, src_ny);
					const float rv = source.rho[si];
					const float ux = source.u.x[si], uy = source.u.y[si], uz = source.u.z[si];
					const uchar fl = source.flags[si];
					const float tv = has_temp ? source.T[si] : 1.0f;
					for (uint32_t qz = 0u; qz < q; ++qz) {
						const uint64_t oz = begin_fine + (uint64_t)z * q + qz;
						for (uint32_t qy = 0u; qy < q; ++qy) {
							const uint64_t row_base = index_3d(x * q, y * q + qy, (uint32_t)oz, out.nx, out.ny);
							for (uint32_t qx = 0u; qx < q; ++qx) {
								const std::size_t dst = (std::size_t)(row_base + qx);
								out.rho[dst] = rv;
								out.u[3u * dst + 0u] = ux; out.u[3u * dst + 1u] = uy; out.u[3u * dst + 2u] = uz;
								out.flags[dst] = fl;
								if (has_temp) out.temperature[dst] = tv;
							}
						}
					}
				}
			}
		});
	}
	return out.valid();
}

} // namespace luw
