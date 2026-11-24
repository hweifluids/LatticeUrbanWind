#pragma once

#include "../utilities.hpp"
#include "lattice_config.hpp"

#include <string>

namespace luw::cases {

struct CaseContext;

struct BaseTransportResolution {
	float common_scale = 1.0f;
	float requested_nu_lbm = 0.0f;
	float requested_alpha_lbm = 0.0f;
	float requested_momentum_tau = 0.5f;
	float requested_thermal_tau = 0.5f;
	float effective_nu_si = 0.0f;
	float effective_alpha_si = 0.0f;
	float effective_nu_lbm = 0.0f;
	float effective_alpha_lbm = 0.0f;
	float effective_momentum_tau = 0.5f;
	float effective_thermal_tau = 0.5f;
};

struct CasePhysics {
	float si_ref_u = 10.0f;
	float u_scale = 0.0f;
	float z_off = 0.0f;
	float si_beta_air = 0.0f;
	static constexpr float si_gravity = 9.80665f;
	float lbm_nu = 0.0f;
	float lbm_alpha = 0.0f;
	BaseTransportResolution base_transport;
	float lbm_beta = 0.0f;
	float lbm_buoyancy_gz = 0.0f;
};

void set_initial_units(CaseContext& ctx);
void resolve_base_transport(CaseContext& ctx, const std::string& scope, bool show_info);
void print_base_transport(const CaseContext& ctx, const std::string& scope, const BaseTransportResolution& resolved);
void set_buoyancy_coefficients(CaseContext& ctx);
void update_coriolis(CaseContext& ctx, bool show_info);

} // namespace luw::cases
