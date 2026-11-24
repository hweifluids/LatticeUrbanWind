#include "setup.hpp"
#include "info.hpp"
#include "luw/case_runner.hpp"
#include "luw/config_dump.hpp"
#include "luw/console_log.hpp"
#include "luw/launch.hpp"
#include "luw/progress.hpp"
#include "luw/status_line.hpp"

#include <atomic>
#include <exception>

extern std::atomic<int> fluidx3d_exit_code;

void main_setup() {
	info.suppress_live_update = true;
	info.live_update_poll = &luw::app::poll_run_progress;

	luw::app::LaunchOptions options = luw::app::parse_launch_options(main_arguments);
	if (options.help || !options.error.empty()) {
		if (!options.error.empty()) print("FluidX3D: " + options.error + "\n");
		print(luw::app::usage_text());
		fluidx3d_exit_code.store(options.error.empty() ? 0 : 2);
		return;
	}
	if ((options.parse_only || !options.dump_config.empty()) && options.case_arguments.empty()) {
		print("FluidX3D: --parse-only and --dump-config require a deck path argument.\n");
		print(luw::app::usage_text());
		fluidx3d_exit_code.store(2);
		return;
	}

	string invalid_progress;
	const luw::app::ProgressOutput from_environment =
		luw::app::progress_output_from_environment(invalid_progress);
	if (!invalid_progress.empty()) {
		print_warning("CULBM_PROGRESS/FLUIDX3D_PROGRESS=" + invalid_progress +
		              " is not line, json or off; the default progress output is used.");
	}
	luw::app::run_progress().select_output(
		options.progress != luw::app::ProgressOutput::automatic
			? options.progress : from_environment);

	if (!options.dump_config.empty()) {
		luw::cases::ConfigDump::select(options.dump_config);
	}
	luw::app::set_parse_only(options.parse_only);
	luw::app::set_case_arguments(std::move(options.case_arguments));

	try {
		luw::run::run_deck_cases();
		luw::run::close_console_log_file();
		fluidx3d_exit_code.store(0);
	} catch (const luw::CaseAbortError& error) {
		luw::run::close_console_log_file();
		fluidx3d_exit_code.store(error.exit_code() != 0 ? error.exit_code() : 1);
	} catch (const std::exception& error) {
		luw::run::close_console_log_file();
		print_message(string("Unhandled exception: ") + error.what(), "Error", color_red);
		fluidx3d_exit_code.store(1);
	}
}
