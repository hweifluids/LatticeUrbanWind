#pragma once

#include "lattice_config.hpp"

#include <string>

class LBM;

namespace luw::cases {
struct CaseContext;
struct CaseSettings;
}

namespace luw::bc {

void update_buffer_nudging(cases::CaseContext& ctx, bool show_info, const std::string& downstream_bc_runtime);
void update_top_sponge(cases::CaseContext& ctx, bool show_info);
void print_profile_buffer_nudging(const cases::CaseContext& ctx);
void configure_temperature_outlet(LBM& solver, const cases::CaseSettings& deck, const std::string& bc);

} // namespace luw::bc
