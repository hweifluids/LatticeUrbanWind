#pragma once

#include "../utilities.hpp"

#include <string>

namespace luw::cases {
struct CaseSettings;
}

namespace luw::run {

std::string now_str();
std::string now_stamp_str();
bool set_console_log_file(const std::string& path);
void close_console_log_file();
std::string init_console_log_file(const std::string& project_dir);
void open_case_log(const cases::CaseSettings& deck);

} // namespace luw::run
