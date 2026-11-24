#pragma once

#include "patch_fields.hpp"

#include <string>
#include <vector>

class LBM;

namespace luw {
struct NestedCommonFinestTerrain;
}

namespace luw::cases {
struct CaseContext;
}

namespace luw::bc {

void build_normal_boundaries(cases::CaseContext& ctx, LBM& solver, float z0_lbmu);

void initialize_uniform_velocity(LBM& solver, const float3& u);
void apply_velocity_boundaries(LBM& solver, const float3& u, const std::string& downstream_bc_runtime,
                               bool downstream_open_face);

struct ProfileInflow {
	std::vector<float> profile_u_lbmu;
	float3 origin_lbmu = float3(0.0f);
	float flat_ground_lbmu = 0.0f;
	GroundPlane2D profile_ground_plane;
	bool use_profile_dem_ground = false;
	float ground_z_min_lbm = 0.0f;
	float ground_z_max_lbm = 0.0f;
	float solver_top_si = 0.0f;
	float core_top_si = 0.0f;
	float ground_min_si = 0.0f;
	float ground_max_si = 0.0f;
	float profile_table_top_si = 0.0f;
	uint profile_steps = 0u;
	float u_min_prof = 0.0f;
	float u_max_prof = 0.0f;
};

void prepare_profile_inflow(cases::CaseContext& ctx, ProfileInflow& profile);
float profile_speed_lbmu(const ProfileInflow& profile, float pos_z, float ground_z);
void build_profile_case_boundaries(cases::CaseContext& ctx, const ProfileInflow& profile, LBM& solver,
                                   float dir_x, float dir_y, const std::string& case_downstream_bc,
                                   bool use_cuda_vertical_nesting,
                                   luw::NestedCommonFinestTerrain& nested_profile_terrain,
                                   bool& nested_profile_terrain_active);

} // namespace luw::bc
