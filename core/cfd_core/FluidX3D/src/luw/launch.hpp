#pragma once

#include "progress.hpp"

#include <string>
#include <vector>

namespace luw::app {

struct LaunchOptions {
	std::vector<std::string> case_arguments;
	ProgressOutput progress = ProgressOutput::automatic;
	std::string dump_config;
	bool parse_only = false;
	bool help = false;
	std::string error;
};

LaunchOptions parse_launch_options(const std::vector<std::string>& words);
ProgressOutput progress_output_from_environment(std::string& invalid);
std::string usage_text();

void set_case_arguments(std::vector<std::string> arguments);
const std::vector<std::string>& case_arguments();

void set_parse_only(bool enabled);
bool parse_only_mode();

} // namespace luw::app
