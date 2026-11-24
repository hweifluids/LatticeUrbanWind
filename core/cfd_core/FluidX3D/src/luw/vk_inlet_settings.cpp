#include "vk_inlet_settings.hpp"
#include "patch_fields.hpp"
#include "../units.hpp"

#include <algorithm>
#include <cmath>

namespace luw::bc {

namespace {

uint tracked_buffer_mb_setup(const ulong bytes) {
	const ulong whole_mb = bytes / 1048576ull;
	const ulong rounded_mb = whole_mb + (bytes % 1048576ull != 0ull);
	return (uint)std::min<ulong>((ulong)max_uint, rounded_mb);
}

} // namespace

const char* vk_face_mode_name(const VkInletFaceMode mode) {
	if (mode == VkInletFaceMode::AUTO_SIDES) return "AUTO_SIDES";
	if (mode == VkInletFaceMode::EXCLUDE_DOWNSTREAM) return "EXCLUDE_DOWNSTREAM";
	if (mode == VkInletFaceMode::EXCLUDE_DOWNSTREAM_SIDES) return "EXCLUDE_DOWNSTREAM_SIDES";
	if (mode == VkInletFaceMode::ALL_SIDES) return "ALL_SIDES";
	if (mode == VkInletFaceMode::ALL_SELECTED) return "ALL_SELECTED";
	return "TARGET_INFLOW";
}

VkInletFaceMode resolve_vk_face_mode(const VkInletFaceMode mode, const bool inflow_only) {
	if (mode != VkInletFaceMode::AUTO_SIDES) return mode;
	return inflow_only ? VkInletFaceMode::EXCLUDE_DOWNSTREAM_SIDES : VkInletFaceMode::ALL_SIDES;
}

const char* vk_uc_mode_name(const VkInletUcMode mode) {
	return (mode == VkInletUcMode::NORM_MEAN) ? "NORM_MEAN" : "NORMAL_COMPONENT";
}

uint estimate_vk_inlet_extra_mb_per_device(const VkInletSettings& vk_inlet_settings,
                                           const uint Nx, const uint Ny, const uint Nz) {
	if (!vk_inlet_settings.enable || Nx < 2u || Ny < 2u || Nz < 2u) {
		return 0u;
	}
	const ulong nz_side = Nz > 2u ? (ulong)(Nz - 2u) : 0ull;
	const ulong nx_inner = Nx > 2u ? (ulong)(Nx - 2u) : 0ull;
	const ulong point_count_upper =
		2ull * (ulong)Ny * nz_side +
		2ull * nx_inner * nz_side +
		(ulong)Nx * (ulong)Ny;
	const ulong mode_stride = 5ull * (ulong)std::max(1, vk_inlet_settings.nmodes);

	uint memory_mb = 0u;
	memory_mb += tracked_buffer_mb_setup(point_count_upper * sizeof(ulong));
	memory_mb += tracked_buffer_mb_setup(point_count_upper * sizeof(uchar));
	memory_mb += tracked_buffer_mb_setup(point_count_upper * 7ull * sizeof(float));
	memory_mb += tracked_buffer_mb_setup(mode_stride * 10ull * sizeof(float));
	return memory_mb;
}

VkInletRuntimeConfig make_vk_runtime_config(const VkInletSettings& vk_inlet_settings,
                                            const std::string& downstream_bc_runtime) {
	VkInletRuntimeConfig cfg;
	cfg.enable = vk_inlet_settings.enable;
	cfg.ti = vk_inlet_settings.ti;
	cfg.sigma_lbm = units.u(vk_inlet_settings.sigma_si);
	cfg.L_lbm = units.x(vk_inlet_settings.L_si);
	cfg.nmodes = vk_inlet_settings.nmodes;
	cfg.seed = vk_inlet_settings.seed;
	cfg.update_stride = vk_inlet_settings.update_stride;
	cfg.uc_mode = vk_inlet_settings.uc_mode;
	cfg.same_realization_all_faces = vk_inlet_settings.same_realization_all_faces;
	cfg.stride_interpolation = vk_inlet_settings.stride_interpolation;
	cfg.inflow_only = vk_inlet_settings.inflow_only;
	cfg.face_mode = resolve_vk_face_mode(vk_inlet_settings.face_mode, vk_inlet_settings.inflow_only);
	cfg.anisotropy_scale = vk_inlet_settings.anisotropy_scale;
	cfg.downstream_face_id = downstream_face_id_from_bc(downstream_bc_runtime);
	if (cfg.enable && !(cfg.L_lbm > 0.0f)) {
		println("| WARNING: vk_inlet_l converts to non-positive LBM value. Disabled.            |");
		cfg.enable = false;
	}
	if (cfg.enable && !(cfg.ti > 0.0f || cfg.sigma_lbm > 0.0f)) {
		println("| WARNING: vk_inlet_ti/sigma converts to non-positive LBM value. Disabled.     |");
		cfg.enable = false;
	}
	if (cfg.enable && cfg.ti > 0.0f && cfg.sigma_lbm > 0.0f) {
		println("| VK inlet note   | TI mode is active; vk_inlet_sigma acts only as fallback.   |");
	}
	if (!(std::isfinite(cfg.anisotropy_scale.x) && std::isfinite(cfg.anisotropy_scale.y) && std::isfinite(cfg.anisotropy_scale.z) &&
	      cfg.anisotropy_scale.x >= 0.0f && cfg.anisotropy_scale.y >= 0.0f && cfg.anisotropy_scale.z >= 0.0f)) {
		println("| WARNING: vk_inlet_anisotropy has invalid component(s). Reset to [1,1,1].     |");
		cfg.anisotropy_scale = float3(1.0f, 1.0f, 1.0f);
	}
	if (cfg.nmodes > k_vk_nmodes_max) cfg.nmodes = k_vk_nmodes_max;
	if (cfg.nmodes <= 0) cfg.nmodes = k_vk_nmodes_default;
	if (cfg.update_stride <= 0) cfg.update_stride = 1;
	return cfg;
}

} // namespace luw::bc
