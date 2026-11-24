#pragma once

#include "../utilities.hpp"

#include <string>

namespace luw::bc {

constexpr int k_vk_nmodes_default = 256;
constexpr int k_vk_nmodes_max = 512;

enum class VkInletUcMode {
	NORM_MEAN = 0,
	NORMAL_COMPONENT = 1
};

enum class VkInletFaceMode {
	AUTO_SIDES = 0,
	TARGET_INFLOW = 1,
	EXCLUDE_DOWNSTREAM = 2,
	EXCLUDE_DOWNSTREAM_SIDES = 3,
	ALL_SIDES = 4,
	ALL_SELECTED = 5
};

const char* vk_face_mode_name(VkInletFaceMode mode);
const char* vk_uc_mode_name(VkInletUcMode mode);
VkInletFaceMode resolve_vk_face_mode(VkInletFaceMode mode, bool inflow_only);

struct VkInletSettings {
	bool enable = true;
	float ti = 0.05f;
	float sigma_si = 0.0f;
	float L_si = 100.0f;
	int nmodes = k_vk_nmodes_default;
	ulong seed = 100ull;
	int update_stride = 1;
	VkInletUcMode uc_mode = VkInletUcMode::NORM_MEAN;
	bool same_realization_all_faces = true;
	bool stride_interpolation = false;
	bool inflow_only = false;
	VkInletFaceMode face_mode = VkInletFaceMode::AUTO_SIDES;
	float3 anisotropy_scale = float3(1.0f, 1.0f, 1.0f);
};

struct VkInletRuntimeConfig {
	bool enable = true;
	float ti = 0.05f;
	float sigma_lbm = 0.0f;
	float L_lbm = 100.0f;
	int nmodes = k_vk_nmodes_default;
	ulong seed = 100ull;
	int update_stride = 1;
	VkInletUcMode uc_mode = VkInletUcMode::NORM_MEAN;
	bool same_realization_all_faces = true;
	bool stride_interpolation = false;
	bool inflow_only = false;
	VkInletFaceMode face_mode = VkInletFaceMode::AUTO_SIDES;
	float3 anisotropy_scale = float3(1.0f, 1.0f, 1.0f);
	int downstream_face_id = -1;
	float coordinate_scale = 1.0f;
	float3 coordinate_offset = float3(0.0f);
	bool allow_top_face = true;
	bool has_top_coordinate_z = false;
	float top_coordinate_z = 0.0f;
};

VkInletRuntimeConfig make_vk_runtime_config(const VkInletSettings& vk_inlet_settings,
                                            const std::string& downstream_bc_runtime);

uint estimate_vk_inlet_extra_mb_per_device(const VkInletSettings& vk_inlet_settings,
                                           uint Nx, uint Ny, uint Nz);

} // namespace luw::bc
