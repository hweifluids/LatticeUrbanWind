#include "boundaries.hpp"
#include "console_log.hpp"
#include "context.hpp"
#include "fluxcorrection.hpp"
#include "nested_solver.hpp"
#include "report.hpp"
#include "status_line.hpp"
#include "../lbm.hpp"

#include <atomic>
#include <cfloat>
#include <cmath>

namespace luw::bc {

using namespace luw::cases;
using run::now_str;

namespace {

void initialize_profile_velocity(const ProfileInflow& profile, LBM& solver,
                                 const std::vector<float>& ground_xy,
                                 const float dir_x, const float dir_y) {
	const uint Nx = solver.get_Nx();
	const ulong Ntot = solver.get_N();
	parallel_for(Ntot, [&](ulong n) {
		uint x, y, z;
		solver.coordinates(n, x, y, z);
		if ((solver.flags[n] & TYPE_S) != 0u) {
			solver.u.x[n] = 0.0f; solver.u.y[n] = 0.0f; solver.u.z[n] = 0.0f;
			return;
		}
		const float ground_z = ground_xy[(ulong)y * (ulong)Nx + (ulong)x];
		const float u_mag = profile_speed_lbmu(profile, solver.position(x, y, z).z, ground_z);
		solver.u.x[n] = dir_x * u_mag;
		solver.u.y[n] = dir_y * u_mag;
		solver.u.z[n] = 0.0f;
	});
}

void apply_profile_boundaries(const ProfileInflow& profile, LBM& solver,
                              const std::vector<float>& ground_xy,
                              const float dir_x, const float dir_y,
                              const std::string& downstream_bc_runtime,
                              const bool downstream_open_face,
                              const int top_sponge_side_ref_z_cap) {
	const uint Nx = solver.get_Nx(), Ny = solver.get_Ny(), Nz = solver.get_Nz();
	const ulong Ntot = solver.get_N();
	std::atomic<ulong> mapped_bc{ 0ull }, terrain_solid_bc{ 0ull }, outlet_bc{ 0ull };
	parallel_for(Ntot, [&](ulong n) {
		uint x, y, z;
		solver.coordinates(n, x, y, z);
		if (z == 0u) {
			solver.flags[n] = TYPE_S;
			solver.u.x[n] = 0.0f; solver.u.y[n] = 0.0f; solver.u.z[n] = 0.0f;
			return;
		}
		const bool is_boundary = (x == 0u || x == Nx - 1u || y == 0u || y == Ny - 1u || z == Nz - 1u);
		if (!is_boundary || (solver.flags[n] & TYPE_S) != 0u) return;

		const float ground_z = ground_xy[(ulong)y * (ulong)Nx + (ulong)x];
		const float pos_z = solver.position(x, y, z).z;
		if (pos_z <= ground_z) {
			solver.flags[n] = TYPE_S;
			solver.u.x[n] = 0.0f; solver.u.y[n] = 0.0f; solver.u.z[n] = 0.0f;
			terrain_solid_bc.fetch_add(1ull, std::memory_order_relaxed);
			return;
		}
		solver.flags[n] = (uchar)(solver.flags[n] | TYPE_E);
		if (downstream_open_face && is_downstream_boundary_cell(x, y, z, Nx, Ny, Nz, downstream_bc_runtime)) {
			outlet_bc.fetch_add(1ull, std::memory_order_relaxed);
			return;
		}
		float pos_z_eval = pos_z;
		const bool is_side = (x == 0u || x == Nx - 1u || y == 0u || y == Ny - 1u);
		if (is_side && top_sponge_side_ref_z_cap >= 0 && (int)z > top_sponge_side_ref_z_cap) {
			pos_z_eval = solver.position(x, y, (uint)top_sponge_side_ref_z_cap).z;
		}
		const float u_mag = profile_speed_lbmu(profile, pos_z_eval, ground_z);
		solver.u.x[n] = dir_x * u_mag;
		solver.u.y[n] = dir_y * u_mag;
		solver.u.z[n] = 0.0f;
		mapped_bc.fetch_add(1ull, std::memory_order_relaxed);
	});
	println("| Velocity BC     | profile boundaries mapped: " + to_string(mapped_bc.load()) + " cells                |");
	if (outlet_bc.load(std::memory_order_relaxed) > 0ull)
		println("|                 | downstream outlet cells: " + to_string(outlet_bc.load()) + " (no fixed velocity)        |");
	if (terrain_solid_bc.load(std::memory_order_relaxed) > 0ull)
		println("|                 | boundary cells below local terrain -> solid: " + to_string(terrain_solid_bc.load()) + "                     |");
}

} // namespace

void build_profile_case_boundaries(CaseContext& ctx, const ProfileInflow& profile, LBM& solver,
                                   const float dir_x, const float dir_y, const std::string& case_downstream_bc,
                                   const bool use_cuda_vertical_nesting,
                                   luw::NestedCommonFinestTerrain& nested_profile_terrain,
                                   bool& nested_profile_terrain_active) {
	const CaseSettings& deck = ctx.deck;
	const CaseDomain& domain = ctx.domain;
	const uint Nx = solver.get_Nx(), Ny = solver.get_Ny(), Nz = solver.get_Nz();
	std::vector<float> ground_xy((ulong)Nx * (ulong)Ny, profile.flat_ground_lbmu);
	if (profile.use_profile_dem_ground) {
		const float zmin = solver.position(0u, 0u, 0u).z;
		const float zmax = solver.position(0u, 0u, Nz - 1u).z;
		parallel_for((ulong)Nx * (ulong)Ny, [&](ulong id) {
			const uint x = (uint)(id % (ulong)Nx);
			const uint y = (uint)(id / (ulong)Nx);
			const float3 pxy = solver.position(x, y, 0u);
			float zg = profile.profile_ground_plane.eval_xy(pxy.x, pxy.y);
			if (!std::isfinite(zg)) zg = profile.flat_ground_lbmu;
			ground_xy[id] = fminf(fmaxf(zg, zmin), zmax);
		});
		float gmin = +FLT_MAX, gmax = -FLT_MAX;
		for (const float zg : ground_xy) { gmin = fminf(gmin, zg); gmax = fmaxf(gmax, zg); }
		println("| Terrain ground  | mapped z(SI) range " +
		        to_string(units.si_x(gmin - profile.origin_lbmu.z), 3u) + " .. " +
		        to_string(units.si_x(gmax - profile.origin_lbmu.z), 3u) + " m                     |");

		if (use_cuda_vertical_nesting) {
			const uint ratio = domain.cuda_vertical_nesting_plan.levels.front().ratio_to_coarse;
			const uint fine_nx = Nx * ratio, fine_ny = Ny * ratio;
			nested_profile_terrain.nx = fine_nx;
			nested_profile_terrain.ny = fine_ny;
			nested_profile_terrain.solid_below_z.assign((size_t)fine_nx * (size_t)fine_ny, -FLT_MAX);
			const float inv_ratio = 1.0f / (float)ratio;
			parallel_for((ulong)fine_nx * (ulong)fine_ny, [&](ulong id) {
				const uint fx = (uint)(id % (ulong)fine_nx);
				const uint fy = (uint)(id / (ulong)fine_nx);
				const float cx = ((float)fx + 0.5f) * inv_ratio - 0.5f;
				const float cy = ((float)fy + 0.5f) * inv_ratio - 0.5f;
				float zg = profile.profile_ground_plane.eval_xy(profile.origin_lbmu.x + cx, profile.origin_lbmu.y + cy);
				if (!std::isfinite(zg)) zg = profile.flat_ground_lbmu;
				zg = fminf(fmaxf(zg, zmin), zmax);
				nested_profile_terrain.solid_below_z[(size_t)id] = ((zg - profile.origin_lbmu.z) - 0.5f) * (float)ratio + 0.5f;
			});
			nested_profile_terrain_active = nested_profile_terrain.valid();
			if (!nested_profile_terrain_active) abort_case("| Terrain raster  | nested DEM construction failed; aborting nested case. |");
			print_kv_row("Terrain raster", "DEM sampled directly on " + to_string((ulong)fine_nx) + "x" + to_string((ulong)fine_ny) + " common-finest cells");
		}
	}

	if (profile.use_profile_dem_ground) {
		std::atomic<ulong> clipped{ 0ull };
		parallel_for(solver.get_N(), [&](ulong n) {
			if ((solver.flags[n] & TYPE_S) != 0u) return;
			uint x, y, z;
			solver.coordinates(n, x, y, z);
			if (solver.position(x, y, z).z < ground_xy[(ulong)y * (ulong)Nx + (ulong)x]) {
				solver.flags[n] = TYPE_S;
				solver.u.x[n] = 0.0f; solver.u.y[n] = 0.0f; solver.u.z[n] = 0.0f;
				clipped.fetch_add(1ull, std::memory_order_relaxed);
			}
		});
		if (clipped.load(std::memory_order_relaxed) > 0ull) {
			println("| Terrain clip    | below-terrain cells forced to solid: " + to_string(clipped.load()) + "                    |");
		}
	}

	emit_progress_stage("interface_interpolation", "Interface interpolation", "Applying profile boundary conditions", 0ll, 1ll, true);
	initialize_profile_velocity(profile, solver, ground_xy, dir_x, dir_y);
	apply_profile_boundaries(profile, solver, ground_xy, dir_x, dir_y, case_downstream_bc, deck.downstream_open_face, domain.top_sponge_side_ref_z_cap);
	emit_progress_stage("interface_interpolation", "Interface interpolation", "Profile boundary conditions completed", 1ll, 1ll, false);
	print_kv_row("Boundary init", "complete. Time: [" + now_str() + "]");

	auto eval = [&](const float3& q) -> float3 {
		uint x, y, z;
		solver.coordinates(q, x, y, z);
		const float ground_z = ground_xy[(ulong)y * (ulong)Nx + (ulong)x];
		float pos_z_eval = q.z;
		const bool is_side = (x == 0u || x == Nx - 1u || y == 0u || y == Ny - 1u);
		if (is_side && domain.top_sponge_side_ref_z_cap >= 0 && (int)z > domain.top_sponge_side_ref_z_cap) {
			pos_z_eval = solver.position(x, y, (uint)domain.top_sponge_side_ref_z_cap).z;
		}
		const float u_mag = profile_speed_lbmu(profile, pos_z_eval, ground_z);
		return float3(dir_x * u_mag, dir_y * u_mag, 0.0f);
	};
	run_case_flux_correction(solver, deck.flux_correction, case_downstream_bc, eval);
}

} // namespace luw::bc
