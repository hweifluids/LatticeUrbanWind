#pragma once

#include "temperature_limits.hpp"
#include "patch_fields.hpp"

#include <string>
#include <vector>

class LBM;

namespace luw::cases {
struct CaseContext;
}

namespace luw::bc {

struct ThermalReference {
	float temperature_ref_kelvin = k_temperature_ref_kelvin;
	float temperature_scale_kelvin = k_temperature_ref_kelvin;
	bool temperature_ref_adaptive = false;
	bool temperature_scale_adaptive = false;
	bool boussinesq_temperature_range_checked = false;
	float boussinesq_max_relative_temperature_difference = 0.0f;
	bool thermal_boundary_available = false;
	luw::cfd::ThermalCouplingDecision thermal_coupling;
};

void resolve_thermal_coupling_stage(cases::CaseContext& ctx);

class NormalTemperatureBoundary {
public:
	NormalTemperatureBoundary(const cases::CaseContext& ctx, LBM& solver, bool use_patch_face_bc);

	void map_patch_faces(int downstream_patch);
	void map_high_order(std::vector<float3>&& P_temp, std::vector<float3>&& Tv, float z_base_threshold_lbmu);
	void map_low_order(std::vector<float3>&& P_temp, std::vector<float3>&& Tv, float z0_lbmu, float z_off);
	void apply_ground_temperature_plane_bc(const string& order_tag);
	void report_temperature_bc_summary(const string& tag);

private:
	const cases::CaseContext& ctx_;
	LBM& solver;
	const bool use_temperature_bc;
	const float T_bc_min_lbm;
	const float T_bc_max_lbm;
	const std::string& downstream_bc;
	const bool downstream_open_face;
	std::vector<PatchSurfaceField2D> patch_temperature_fields;
	GroundPlane2D ground_temp_plane;
	bool use_ground_temperature_bc = false;
};

} // namespace luw::bc
