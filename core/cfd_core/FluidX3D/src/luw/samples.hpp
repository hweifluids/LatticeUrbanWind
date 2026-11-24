#pragma once

#include "temperature_limits.hpp"
#include "../utilities.hpp"

#include <vector>

namespace luw::bc {

struct SamplePoint {
	float3 p;
	float3 u;
	float T = k_temperature_ref_kelvin;
	int patch = -1;
};

struct ProfileSample { float z; float u; };

std::vector<SamplePoint> read_samples(const string& csv_path,
                                      bool* has_temperature_column = nullptr,
                                      ulong* rows_with_temperature = nullptr,
                                      float* temperature_min_si = nullptr,
                                      float* temperature_max_si = nullptr,
                                      bool* has_patch_column = nullptr,
                                      ulong* rows_with_patch = nullptr,
                                      bool* samples_valid = nullptr);

std::vector<ProfileSample> read_profile_dat(const string& path);

float interpolate_profile_cubic(const std::vector<float>& z,
                                const std::vector<float>& u,
                                float zq);

} // namespace luw::bc
