#pragma once

#include "../lbm.hpp"

#include <functional>
#include <string>

namespace luw::bc {

void apply_flux_correction(LBM& solver,
                           const std::string& downstream_bc,
                           const std::function<float3(const float3&)>& inlet_eval,
                           bool show_report,
                           double* avg_delta_mps,
                           double* net_before,
                           double* net_after);

void run_case_flux_correction(LBM& solver, bool enabled, const std::string& downstream_bc,
                              const std::function<float3(const float3&)>& eval,
                              const std::function<void()>& after = std::function<void()>());

} // namespace luw::bc
