#pragma once

#include "../utilities.hpp"

#include <string>

namespace luw::cases {

struct CaseContext;
struct CaseSettings;

string hr_plain();
void print_section_title(const string& title);
void print_kv_row(const string& key, const string& value);
void print_runtime_kv(const string& key, const string& value);
void print_runtime_section(const string& title);
std::string fmtf(float v, int prec = 4);
std::string format_tag(float v);
void emit_progress_stage(const std::string& stage, const std::string& label, const std::string& detail,
                         long long current = -1ll, long long total = -1ll, bool indeterminate = true);
string avg_turbulence_output_desc(const CaseSettings& deck);

void print_setup_banner();
void print_parameter_information(const CaseContext& ctx);
void print_domain_report(const CaseContext& ctx);
void print_reference_report(const CaseContext& ctx);

} // namespace luw::cases
