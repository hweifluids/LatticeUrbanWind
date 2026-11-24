#include "console_log.hpp"
#include "config_dump.hpp"
#include "launch.hpp"
#include "settings.hpp"

#include <chrono>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <mutex>
#include <sstream>
#include <stdexcept>

namespace luw::run {

namespace {

std::mutex& log_mutex() {
	static std::mutex m;
	return m;
}

std::ofstream& log_stream() {
	static std::ofstream f;
	return f;
}

void log_sink_write(const std::string& text) {
	std::lock_guard<std::mutex> lock(log_mutex());
	std::ofstream& f = log_stream();
	if(f.is_open()) {
		f << text;
		f.flush();
	}
}

} // namespace

std::string now_str() {
	using namespace std::chrono;
	const auto now = system_clock::now();
	const std::time_t tt = system_clock::to_time_t(now);
	std::tm tm{};
#ifdef _WIN32
	if(localtime_s(&tm, &tt) != 0) throw std::runtime_error("Failed to get local time.");
#else
	if(localtime_r(&tt, &tm) == nullptr) throw std::runtime_error("Failed to get local time.");
#endif
	std::stringstream ss;
	ss << std::put_time(&tm, "%Y%m%d %T");
	return ss.str();
}

std::string now_stamp_str() {
	using namespace std::chrono;
	const auto now = system_clock::now();
	const std::time_t tt = system_clock::to_time_t(now);
	std::tm tm{};
#ifdef _WIN32
	if(localtime_s(&tm, &tt) != 0) throw std::runtime_error("Failed to get local time.");
#else
	if(localtime_r(&tt, &tm) == nullptr) throw std::runtime_error("Failed to get local time.");
#endif
	std::stringstream ss;
	ss << std::put_time(&tm, "%Y%m%d%H%M%S");
	return ss.str();
}

bool set_console_log_file(const std::string& path) {
	std::lock_guard<std::mutex> lock(log_mutex());
	std::ofstream& f = log_stream();
	if(f.is_open()) f.close();
	if(path.empty()) {
		fluidx3d_console_log_sink() = nullptr;
		return true;
	}
	f.open(path, std::ios::out | std::ios::app);
	if(!f.is_open()) {
		fluidx3d_console_log_sink() = nullptr;
		return false;
	}
	fluidx3d_console_log_sink() = &log_sink_write;
	return true;
}

void close_console_log_file() {
	set_console_log_file("");
}

std::string init_console_log_file(const std::string& project_dir) {
	if(project_dir.empty()) return "";
	std::filesystem::path log_dir = std::filesystem::path(project_dir) / "proj_temp";
	std::error_code ec;
	std::filesystem::create_directories(log_dir, ec);
	if(ec) return "";
	const std::string log_name = now_stamp_str() + "_lbm.log";
	const std::filesystem::path log_path = log_dir / log_name;
	return set_console_log_file(log_path.string()) ? log_path.string() : "";
}

void open_case_log(const cases::CaseSettings& deck) {
	if(cases::ConfigDump::enabled() || app::parse_only_mode()) return;
	const std::string lbm_log_path = init_console_log_file(deck.parent);
	if(!lbm_log_path.empty()) {
		println("| Console log     | " + lbm_log_path + " |");
	} else {
		println("| WARNING: failed to create proj_temp log file.                               |");
	}
}

} // namespace luw::run
