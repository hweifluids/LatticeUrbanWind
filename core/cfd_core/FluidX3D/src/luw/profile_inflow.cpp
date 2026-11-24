#include "boundaries.hpp"
#include "context.hpp"
#include "report.hpp"
#include "samples.hpp"

#include <algorithm>
#include <cfloat>
#include <cmath>

namespace luw::bc {

using namespace luw::cases;

void prepare_profile_inflow(CaseContext& ctx, ProfileInflow& profile) {
	const CaseSettings& deck = ctx.deck;
	const CaseDomain& domain = ctx.domain;
	const CaseGeometry& geometry = ctx.geometry;
	const CaseTerrain& terrain = ctx.terrain;
	InflowData& inflow = ctx.inflow;
	const CasePhysics& physics = ctx.physics;

	profile.origin_lbmu = float3(
		0.5f - 0.5f * (float)domain.lbm_N.x,
		0.5f - 0.5f * (float)domain.lbm_N.y,
		0.5f - 0.5f * (float)domain.lbm_N.z
	);
	profile.flat_ground_lbmu = profile.origin_lbmu.z + 0.5f +
		domain.cuda_ground_base_height_si * geometry.scale_geom -
		(float)domain.cuda_ground_geometry_shift_cells;
	profile.use_profile_dem_ground = false;
	profile.ground_z_min_lbm = profile.flat_ground_lbmu;
	profile.ground_z_max_lbm = profile.flat_ground_lbmu;

	if (terrain.profile_dem_loaded) {
		const float dem_rx = terrain.profile_dem_xmax - terrain.profile_dem_xmin;
		const float dem_ry = terrain.profile_dem_ymax - terrain.profile_dem_ymin;
		const float stl_rx = geometry.stl_size_si.x;
		const float stl_ry = geometry.stl_size_si.y;
		if (dem_rx > 1.0e-6f && dem_ry > 1.0e-6f && stl_rx > 1.0e-6f && stl_ry > 1.0e-6f) {
			const float dem_to_stl_sx = stl_rx / dem_rx;
			const float dem_to_stl_sy = stl_ry / dem_ry;
			const float scale_warn = fmaxf(fabsf(dem_to_stl_sx - 1.0f), fabsf(dem_to_stl_sy - 1.0f));
			const float off_warn_x = fabsf(terrain.profile_dem_xmin - geometry.stl_min_si.x) / stl_rx;
			const float off_warn_y = fabsf(terrain.profile_dem_ymin - geometry.stl_min_si.y) / stl_ry;
			if (scale_warn > 0.02f || off_warn_x > 0.02f || off_warn_y > 0.02f) {
				println("| Terrain DEM     | WARNING: DEM/STL XY bounds mismatch. Apply affine bounds alignment. |");
				println("|                 | DEM->STL scale x=" + to_string(dem_to_stl_sx, 6u) +
				        ", y=" + to_string(dem_to_stl_sy, 6u) + "                             |");
			}

			std::vector<SamplePoint> dem_ground_samples;
			dem_ground_samples.reserve(terrain.profile_dem_points_raw.size());
			profile.ground_z_min_lbm = +FLT_MAX;
			profile.ground_z_max_lbm = -FLT_MAX;
			for (const auto& dp : terrain.profile_dem_points_raw) {
				const float x_stl_raw = geometry.stl_min_si.x + (dp.x - terrain.profile_dem_xmin) * dem_to_stl_sx;
				const float y_stl_raw = geometry.stl_min_si.y + (dp.y - terrain.profile_dem_ymin) * dem_to_stl_sy;
				const float z_stl_raw = geometry.stl_min_si.z + domain.cuda_ground_base_height_si + dp.elevation;

				const float x_lbm = profile.origin_lbmu.x + 0.5f + (x_stl_raw - geometry.stl_min_si.x) * geometry.scale_geom;
				const float y_lbm = profile.origin_lbmu.y + 0.5f + (y_stl_raw - geometry.stl_min_si.y) * geometry.scale_geom;
				const float z_lbm = profile.origin_lbmu.z + 0.5f +
					(z_stl_raw - geometry.stl_min_si.z) * geometry.scale_geom -
					(float)domain.cuda_ground_geometry_shift_cells;

				if (!std::isfinite(x_lbm) || !std::isfinite(y_lbm) || !std::isfinite(z_lbm)) continue;
				SamplePoint sp;
				sp.p = float3(x_lbm, y_lbm, 0.0f);
				sp.T = z_lbm;
				sp.patch = k_patch_bottom;
				dem_ground_samples.push_back(sp);
				profile.ground_z_min_lbm = fminf(profile.ground_z_min_lbm, z_lbm);
				profile.ground_z_max_lbm = fmaxf(profile.ground_z_max_lbm, z_lbm);
			}

			if (!dem_ground_samples.empty()) {
				profile.profile_ground_plane.build_from_patch0_samples(dem_ground_samples, profile.flat_ground_lbmu);
				profile.use_profile_dem_ground = profile.profile_ground_plane.has_samples();
			}
			if (profile.use_profile_dem_ground) {
				const float gmin_si = units.si_x(profile.ground_z_min_lbm - profile.origin_lbmu.z);
				const float gmax_si = units.si_x(profile.ground_z_max_lbm - profile.origin_lbmu.z);
				println("| Terrain DEM     | profile ground enabled. z(SI) range " +
				        to_string(gmin_si, 3u) + " .. " + to_string(gmax_si, 3u) + " m |");
			} else {
				println("| Terrain DEM     | no valid points after mapping, fallback to flat ground     |");
			}
		} else {
			println("| Terrain DEM     | invalid DEM or STL XY range, fallback to flat ground       |");
		}
	}

	profile.solver_top_si = (domain.lbm_N.z > 0u) ? units.si_x((float)(domain.lbm_N.z - 1u)) : 0.0f;
	profile.core_top_si = (domain.top_sponge_side_ref_z_cap >= 0)
		? units.si_x((float)domain.top_sponge_side_ref_z_cap)
		: profile.solver_top_si;
	profile.ground_min_si = units.si_x(profile.ground_z_min_lbm - profile.origin_lbmu.z);
	profile.ground_max_si = units.si_x(profile.ground_z_max_lbm - profile.origin_lbmu.z);
	if (!std::isfinite(profile.ground_min_si)) profile.ground_min_si = deck.z_si_offset;
	if (!std::isfinite(profile.ground_max_si)) profile.ground_max_si = profile.ground_min_si;
	profile.profile_table_top_si = profile.solver_top_si - profile.ground_min_si;
	if (!std::isfinite(profile.profile_table_top_si) || profile.profile_table_top_si <= 0.0f) {
		profile.profile_table_top_si = std::max(deck.profile_dz_si, deck.si_size.z - profile.ground_min_si);
	}
	profile.profile_table_top_si = std::max(profile.profile_table_top_si, deck.profile_dz_si);

	profile.profile_steps = static_cast<uint>(std::ceil(profile.profile_table_top_si / deck.profile_dz_si));
	inflow.profile_u_si.assign(profile.profile_steps + 1u, 0.0f);
	for (uint i = 0u; i <= profile.profile_steps; ++i) {
		const float zq = std::min(profile.profile_table_top_si, (float)i * deck.profile_dz_si);
		float u_val = interpolate_profile_cubic(inflow.profile_z_samples_si, inflow.profile_u_samples_si, zq);
		if (u_val < 0.0f) u_val = 0.0f;
		inflow.profile_u_si[i] = u_val;
	}

	profile.u_min_prof = inflow.profile_u_si.front();
	profile.u_max_prof = inflow.profile_u_si.front();
	for (const float v : inflow.profile_u_si) {
		if (v < profile.u_min_prof) profile.u_min_prof = v;
		if (v > profile.u_max_prof) profile.u_max_prof = v;
	}
	profile.profile_u_lbmu.assign(inflow.profile_u_si.size(), 0.0f);
	for (size_t i = 0; i < inflow.profile_u_si.size(); ++i) {
		profile.profile_u_lbmu[i] = inflow.profile_u_si[i] * physics.u_scale;
	}
	println("| Profile table   | local-terrain AGL top=" + to_string(profile.profile_table_top_si, 3u) +
	        " m, core_top=" + to_string(profile.core_top_si, 3u) +
	        " m, solver_top=" + to_string(profile.solver_top_si, 3u) + " m |");
	println("| Profile ground  | z(SI) min/max=" + to_string(profile.ground_min_si, 3u) +
	        " / " + to_string(profile.ground_max_si, 3u) + " m |");
	println("| Profile U range | " + alignr(24u, to_string(fmtf(profile.u_min_prof))) +
	        " to " + alignl(16u, to_string(fmtf(profile.u_max_prof))) + " m/s |");
}

float profile_speed_lbmu(const ProfileInflow& profile, const float pos_z, const float ground_z) {
	if (pos_z <= ground_z) return 0.0f;
	const float inv_dz = 1.0f / cases::CaseSettings::profile_dz_si;
	const uint last_idx = static_cast<uint>(profile.profile_u_lbmu.size() - 1u);
	float z_agl_si = units.si_x(pos_z - ground_z);
	if (z_agl_si < 0.0f) z_agl_si = 0.0f;
	long idx_l = std::lround(z_agl_si * inv_dz);
	if (idx_l < 0l) idx_l = 0l;
	uint idx = static_cast<uint>(idx_l);
	if (idx > last_idx) idx = last_idx;
	return profile.profile_u_lbmu[idx];
}

} // namespace luw::bc
