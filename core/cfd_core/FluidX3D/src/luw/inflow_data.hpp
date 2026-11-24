#pragma once

#include "samples.hpp"

#include <vector>

namespace luw::cases {
struct CaseContext;
}

namespace luw::bc {

struct InflowData {
	std::vector<SamplePoint> samples_si;
	bool csv_has_temperature = false;
	ulong csv_rows_with_temperature = 0ull;
	float csv_temp_min_si = k_temperature_ref_kelvin;
	float csv_temp_max_si = k_temperature_ref_kelvin;
	bool csv_has_patch = false;
	ulong csv_rows_with_patch = 0ull;
	bool csv_samples_valid = true;

	std::vector<float> profile_z_samples_si;
	std::vector<float> profile_u_samples_si;
	std::vector<float> profile_u_si;

	std::vector<SamplePoint> samples;
	bool use_temperature_bc = false;
	float T_bc_min_lbm = 1.0f;
	float T_bc_max_lbm = 1.0f;
};

void load_inflow(cases::CaseContext& ctx);
void convert_samples_to_lattice(cases::CaseContext& ctx);
float3 wind_velocity_lbmu(float inflow_si, float angle_deg, float u_scale);

} // namespace luw::bc
