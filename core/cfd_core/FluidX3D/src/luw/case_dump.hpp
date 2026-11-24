#pragma once

#include <string>
#include <vector>

namespace luw::bc {
struct ProfileInflow;
}

namespace luw::cases {

struct CaseContext;
class ConfigDump;

void dump_settings_stage(const CaseContext& ctx);
void dump_domain_stage(const CaseContext& ctx);
void dump_inflow_stage(const CaseContext& ctx);
void dump_geometry_stage(const CaseContext& ctx);
void dump_case_physics(const CaseContext& ctx, ConfigDump& dump);
void dump_case_schedule(const CaseContext& ctx, ConfigDump& dump, const std::string& case_downstream_bc);
void dump_profile_stage(const bc::ProfileInflow& profile, const std::vector<float>& profile_u_si,
                        unsigned total_cases, bool profile_single_case_standard_output);

} // namespace luw::cases
